"""Bounded organic ligand microstate enumeration on experimentally mapped atom names."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from functools import cache
from importlib.metadata import version
from pathlib import Path

from dimorphite_dl import protonate_smiles
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures
from rdkit.Chem.MolStandardize import rdMolStandardize

from .components import Component, _RDKIT_ORDERS


_ORGANIC = {"C", "N", "O", "P", "S", "F", "Cl", "Br", "I", "H"}
_MAX_TAUTOMERS = 24
_MAX_PROTOMERS = 24


@cache
def _feature_factory():
    return ChemicalFeatures.BuildFeatureFactory(str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"))


def _named_molecule(component):
    hydrogens = Counter()
    for first, second, _ in component.bonds:
        if component.atoms[first].element == "H":
            first, second = second, first
        if component.atoms[second].element == "H":
            hydrogens[first] += 1
    names = tuple(name for name, atom in component.atoms.items() if atom.element != "H")
    indices = {name: index for index, name in enumerate(names)}
    molecule = Chem.RWMol()
    for index, name in enumerate(names):
        template = component.atoms[name]
        atom = Chem.Atom(template.element)
        atom.SetAtomMapNum(index + 1)
        atom.SetFormalCharge(template.formal_charge)
        atom.SetNumExplicitHs(max(template.explicit_h_count, hydrogens[name]))
        molecule.AddAtom(atom)
    for first, second, order in component.bonds:
        if first in indices and second in indices:
            left, right = indices[first], indices[second]
            molecule.AddBond(left, right, _RDKIT_ORDERS[order])
            if order == 1.5:
                molecule.GetAtomWithIdx(left).SetIsAromatic(True)
                molecule.GetAtomWithIdx(right).SetIsAromatic(True)
    Chem.SanitizeMol(molecule)
    return molecule, names


def _skeleton(molecule):
    return {
        "atoms": sorted((a.GetAtomMapNum(), a.GetAtomicNum()) for a in molecule.GetAtoms()),
        "edges": sorted(tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum())))
                        for b in molecule.GetBonds()),
    }


def _chemical_state(molecule):
    graph = Chem.Mol(molecule)
    hydrogens = sorted((a.GetAtomMapNum(), a.GetTotalNumHs()) for a in graph.GetAtoms())
    for atom in graph.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(graph), tuple(hydrogens)


def _describe(molecule, names, observed_h, observed_charge, metals, polar):
    atoms = {names[a.GetAtomMapNum() - 1]: a for a in molecule.GetAtoms()}
    hydrogens = {name: atom.GetTotalNumHs() for name, atom in atoms.items()}
    charges = {name: atom.GetFormalCharge() for name, atom in atoms.items()}
    excluded = [f"deposited hydrogen at {name}" for name, number in observed_h.items() if hydrogens[name] < number]
    excluded.extend(f"deposited formal charge at {name}" for name, charge in observed_charge.items()
                    if charges[name] != charge)
    for row in metals:
        name = row["atom"]
        atom = atoms[name]
        if row["state_constraint"] and (
            charges[name] > 0 or (atom.GetSymbol() == "N" and atom.GetIsAromatic() and hydrogens[name] > 0)
        ):
            excluded.append(f"metal coordination requires an available donor at {name}")
    features = {"Donor": set(), "Acceptor": set()}
    for feature in _feature_factory().GetFeaturesForMol(molecule):
        if feature.GetFamily() in features:
            features[feature.GetFamily()].update(names[molecule.GetAtomWithIdx(i).GetAtomMapNum() - 1]
                                                  for i in feature.GetAtomIds())
    supported = [i for i, row in enumerate(polar)
                 if row["atom"] in features["Acceptor" if row["partner_role"] == "donor" else "Donor"]]
    return {
        "net_formal_charge_e": sum(charges.values()), "hydrogens_by_parent": hydrogens,
        "charged_atoms": {name: charge for name, charge in charges.items() if charge},
        "compatible_with_deposited_evidence": not excluded, "excluded_by": sorted(set(excluded)),
        "supported_coupled_contacts": supported,
    }


def ligand_microstates(
    component: Component, *, ph: float, observed_h: dict, observed_charge: dict,
    metals: list, polar: list, fixed_reason: str | None,
) -> tuple[Component, dict]:
    """Keep independent solution candidates and constrain them with local structure evidence."""
    if (not {atom.element for atom in component.atoms.values()} <= _ORGANIC
            or not any(atom.element == "C" for atom in component.atoms.values())
            or any(atom.radical_electrons for atom in component.atoms.values())):
        return component, {"status": "template_state", "reason": fixed_reason or "outside closed-shell organic model"}
    molecule, names = _named_molecule(component)
    if len(Chem.GetMolFrags(molecule)) != 1 or any(a.GetNumRadicalElectrons() for a in molecule.GetAtoms()):
        return component, {"status": "template_state", "reason": "outside connected closed-shell organic model"}

    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetMaxTautomers(_MAX_TAUTOMERS)
    enumerator.SetMaxTransforms(500)
    initial = Chem.MolToSmiles(molecule)
    skeleton = _skeleton(molecule)
    window = (max(0.0, ph - 0.05), min(14.0, ph + 0.05))
    tautomers = enumerator.Enumerate(molecule)
    inputs = dict.fromkeys([initial, *(Chem.MolToSmiles(tautomer) for tautomer in tautomers)])
    by_smiles = {initial: molecule}
    in_window = set()
    clipped = str(tautomers.status) != "Completed"
    for smiles in inputs:
        variants = protonate_smiles(smiles, ph_min=window[0], ph_max=window[1],
                                    precision=1.0, max_variants=_MAX_PROTOMERS)
        clipped |= len(variants) >= _MAX_PROTOMERS
        for variant in variants:
            candidate = Chem.MolFromSmiles(variant)
            if candidate is None or _skeleton(candidate) != skeleton:
                continue
            key = Chem.MolToSmiles(candidate)
            by_smiles[key] = candidate
            in_window.add(key)

    records = {}
    for smiles, candidate in sorted(by_smiles.items()):
        records[smiles] = {
            "mapped_smiles": smiles, "deposited_template": smiles == initial,
            "in_solution_ph_window": smiles in in_window,
            "tautomer_score": enumerator.ScoreTautomer(candidate),
            **_describe(candidate, names, observed_h, observed_charge, metals, polar),
        }
    compatible = [key for key in records if records[key]["compatible_with_deposited_evidence"]]
    best = [key for key in compatible if key in in_window]
    if best:
        # Compare with the source graph as well as predicted solution states.
        # A low-ranking enol should not be chosen solely to preserve a deposited
        # acid proton when every credible predicted solution carboxylate lacks it.
        reference = best + ([initial] if initial in compatible else [])
        high = max(records[key]["tautomer_score"] for key in reference)
        best = [key for key in best if records[key]["tautomer_score"] >= high - 3 or key == initial]
    if best:
        supported = max(len(records[key]["supported_coupled_contacts"]) for key in best)
        best = [key for key in best if len(records[key]["supported_coupled_contacts"]) == supported]
    if fixed_reason:
        selected, basis = initial, fixed_reason
        status = "fixed_template"
    elif clipped and initial in compatible:
        selected, basis = initial, "bounded enumeration reached its limit; retain deposited template"
        status = "competing"
    elif best:
        selected = initial if initial in best else min(best, key=lambda key: (-records[key]["tautomer_score"], key))
        basis = "solution interval, deposited constraints, local contacts, template and tautomer ranking"
        chemical_alternatives = {_chemical_state(by_smiles[key]) for key in best}
        status = "competing" if len(chemical_alternatives) > 1 or clipped else "selected"
    elif initial in compatible:
        selected, basis = initial, "deposited template is compatible; solution candidates disagree with structural evidence"
        status = "structurally_constrained"
    else:
        raise ValueError(f"{component.name}: ligand microstates cannot preserve the deposited H, charge and coordination")

    report = {
        "status": status, "method": "Dimorphite-DL solution protonation and RDKit tautomer enumeration",
        "dimorphite_dl": version("dimorphite-dl"), "rdkit": Chem.rdBase.rdkitVersion,
        "ph": ph, "ph_window": list(window), "enumeration_bounded": clipped,
        "solution_rule_precision": 1.0, "tautomer_score_margin": 3,
        "candidate_probabilities_available": False,
        "selected_mapped_smiles": selected, "decision": basis, "eligible_preferred_candidates": sorted(best),
        "observed_hydrogens_by_parent": observed_h, "deposited_atom_charges": observed_charge,
        "metal_contacts": metals, "coupled_polar_contacts": polar,
        "candidates": [{**row, "selected": key == selected} for key, row in records.items()],
        "atom_map": {str(index): name for index, name in enumerate(names, start=1)},
    }
    if selected == initial:
        return component, report
    chosen = by_smiles[selected]
    updated = dict(component.atoms)
    for atom in chosen.GetAtoms():
        name = names[atom.GetAtomMapNum() - 1]
        updated[name] = replace(updated[name], formal_charge=atom.GetFormalCharge(),
                                explicit_h_count=atom.GetTotalNumHs())
    heavy_bonds = tuple((names[b.GetBeginAtom().GetAtomMapNum() - 1], names[b.GetEndAtom().GetAtomMapNum() - 1],
                         b.GetBondTypeAsDouble()) for b in chosen.GetBonds())
    named_h_bonds = tuple(bond for bond in component.bonds if any(component.atoms[name].element == "H" for name in bond[:2]))
    return replace(component, atoms=updated, bonds=heavy_bonds + named_h_bonds), report
