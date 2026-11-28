"""Evidence-driven protein protonation for an already selected atomic model."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from io import StringIO
from math import isfinite
from string import ascii_letters, digits

import gemmi
import numpy as np
from openmm import app, unit


_PKA = {"ASP": 3.9, "GLU": 4.3, "HIS": 6.0, "CYS": 8.3, "LYS": 10.5, "TYR": 10.1, "ARG": 12.5}
# Each pair is the protonated and deprotonated reference state, respectively.
_STATES = {
    "ASP": ("ASH", "ASP"), "GLU": ("GLH", "GLU"), "HIS": ("HIP", "HIE"),
    "CYS": ("CYS", "CYM"), "LYS": ("LYS", "LYN"), "TYR": ("TYR", "TYM"), "ARG": ("ARG", "ARN"),
}
_ATOM_NAMES = {
    "ASP": {"OD1", "OD2"}, "GLU": {"OE1", "OE2"}, "HIS": {"ND1", "NE2"},
    "CYS": {"SG"}, "LYS": {"NZ"}, "TYR": {"OH"}, "ARG": {"NE", "NH1", "NH2"},
}
_ALIASES = {
    "ASH": ("ASP", "ASH"), "GLH": ("GLU", "GLH"), "LYN": ("LYS", "LYN"),
    "CYM": ("CYS", "CYM"), "CYX": ("CYS", "CYX"), "HID": ("HIS", "HID"), "HIE": ("HIS", "HIE"),
    "HIP": ("HIS", "HIP"), "HSD": ("HIS", "HID"), "HSE": ("HIS", "HIE"), "HSP": ("HIS", "HIP"),
}
_CHARGES = {"ASP": -1, "GLU": -1, "HIP": 1, "CYM": -1, "LYS": 1, "TYM": -1, "ARG": 1}
_HYDROGEN_COUNTS = {
    "ASP": {"OD1": 0, "OD2": 0}, "ASH": {"OD1": 0, "OD2": 1},
    "GLU": {"OE1": 0, "OE2": 0}, "GLH": {"OE1": 0, "OE2": 1},
    "HIP": {"ND1": 1, "NE2": 1}, "HID": {"ND1": 1, "NE2": 0}, "HIE": {"ND1": 0, "NE2": 1},
    "CYS": {"SG": 1}, "CYM": {"SG": 0}, "CYX": {"SG": 0},
    "LYS": {"NZ": 3}, "LYN": {"NZ": 2}, "TYR": {"OH": 1}, "TYM": {"OH": 0},
    "ARG": {"NE": 1, "NH1": 2, "NH2": 2},
}
_THIOLATE_METALS = {"Zn", "Cu", "Fe", "Co", "Ni", "Cd", "Hg"}
_ALLOWED = {
    parent: set(states) | {state for alias_parent, state in _ALIASES.values() if alias_parent == parent}
    for parent, states in _STATES.items()
}


@dataclass(frozen=True)
class ProtonationPlan:
    """OpenMM variant vector plus evidence and the expected donor hydrogen counts."""

    variants: tuple[str | None, ...]
    report: dict


def _residue_key(residue):
    return f"{residue.chain.id}:{residue.id}{residue.insertionCode.strip()}"


def _site(residue):
    return {"chain": residue.chain.id, "residue": residue.id + residue.insertionCode.strip(),
            "resname": residue.name, "residue_index": residue.index}


def _predict_pka(topology, positions, ph):
    try:
        from propka.input import read_molecule_file, read_parameter_file
        from propka.lib import loadOptions
        from propka.molecular_container import MolecularContainer
        from propka.parameters import Parameters
    except ImportError as exc:
        raise RuntimeError("environment pKa prediction requires the project-local PROPKA package") from exc
    chains = list(topology.chains())
    alphabet = ascii_letters + digits
    if len(chains) > len(alphabet) or topology.getNumAtoms() > 99999:
        raise ValueError("PROPKA PDB projection exceeds its unique chain or atom capacity")
    projection = app.Topology()
    aliases = {}
    atoms = {}
    # The temporary PDB gets bijective chain/residue IDs regardless of author ID lengths.
    for chain, letter in zip(chains, alphabet):
        projected_chain = projection.addChain(letter)
        for i, residue in enumerate(chain.residues(), start=1):
            if i > 9999 or len(residue.name) > 3:
                raise ValueError("PROPKA PDB projection exceeds its residue ID or component-name capacity")
            parent = _ALIASES.get(residue.name, (residue.name, None))[0]
            copy = projection.addResidue(parent, projected_chain, str(i))
            aliases[(letter, i)] = residue.index
            for atom in residue.atoms():
                atoms[atom.index] = projection.addAtom(atom.name, atom.element, copy)
    for bond in topology.bonds():
        projection.addBond(atoms[bond.atom1.index], atoms[bond.atom2.index], order=bond.order)
    stream = StringIO()
    app.PDBFile.writeFile(projection, positions, stream, keepIds=True)
    stream.seek(0)
    filename = "uniprotff-protonation.pdb"
    options = loadOptions([f"--pH={ph}", filename])
    parameters = Parameters()
    if not hasattr(parameters, "__annotations__"):
        # PROPKA 3.5.1 parses annotations via its parameter instance. Python
        # 3.14 removed the accidental inheritance from the class dictionary.
        parameters.__annotations__ = type(parameters).__annotations__
    parameters = read_parameter_file(options.parameters, parameters)
    molecule = read_molecule_file(filename, MolecularContainer(parameters, options), stream=stream)
    molecule.calculate_pka()
    estimates = defaultdict(dict)
    conflicts = []
    for group in molecule.conformations["AVR"].groups:
        kind = group.residue_type
        if not group.titratable or kind not in {*_PKA, "N+", "C-"} or not isfinite(group.pka_value):
            continue
        index = aliases.get((group.atom.chain_id, group.atom.res_num))
        if index is None:
            raise RuntimeError("PROPKA returned an unknown projected residue identity")
        pka = float(group.pka_value)
        current = estimates[index].get(kind)
        if current is not None and abs(current - pka) > 0.05:
            conflicts.append((index, kind))
        estimates[index][kind] = pka
    for index, kind in conflicts:
        estimates[index].pop(kind, None)
    return estimates, conflicts


def _contact_data(atoms, positions, contacts, bonded):
    pairs = defaultdict(list)
    for item in contacts:
        if isinstance(item, Mapping):
            endpoints, source, confidence = item.get("atoms"), item.get("source"), item.get("confidence")
        else:
            endpoints, source, confidence = item, "topology coordination annotation", "annotated"
        if (not isinstance(endpoints, Sequence) or len(endpoints) != 2
            or any(type(i) is not int or not 0 <= i < len(atoms) for i in endpoints)
            or endpoints[0] == endpoints[1]):
            raise ValueError("metal coordination contacts require two distinct zero-based atom indices")
        first, second = (atoms[i] for i in endpoints)
        metals = [atom for atom in (first, second)
                  if atom.element is not None and gemmi.Element(atom.element.atomic_number).is_metal]
        if len(metals) != 1:
            continue
        metal = metals[0]
        donor = second if metal == first else first
        symbol = metal.element.symbol
        distance = float(np.linalg.norm(positions[donor.index] - positions[metal.index]))
        edge = tuple(sorted(endpoints))
        modeled_bond = edge in bonded
        endorsed = (confidence in {"annotated", "explicit", "override"} or modeled_bond)
        donor_override = endorsed and (
            1.55 <= distance <= (2.95 if donor.element == app.element.sulfur else 2.65)
            and symbol in {*_THIOLATE_METALS, "Mn", "Mg", "Ca"}
        )
        pairs[donor.residue.index].append({
            "donor": donor.name, "donor_atom_index": donor.index, "metal": symbol, "metal_atom_index": metal.index,
            "metal_residue": _site(metal.residue), "distance_angstrom": distance, "source": source,
            "confidence": confidence, "coordination_model": "bonded" if modeled_bond else "nonbonded",
            "supports_state_assignment": donor_override,
        })
    return pairs


def _observed_hydrogens(atoms, residue, parent, neighbors, xyz):
    relevant = _ATOM_NAMES[parent]
    heavy = [atom for atom in atoms if atom.name in relevant]
    counts = {atom.name: [] for atom in heavy}
    for site in heavy:
        counts[site.name] = [other.name for other in neighbors[site]
                             if other.residue == residue and other.element == app.element.hydrogen]
    attached = {name for names in counts.values() for name in names}
    for atom in atoms:
        if atom.element != app.element.hydrogen or atom.name in attached:
            continue
        # Some programmatically constructed inputs lack explicitly declared
        # hydrogen bonds. Resolve only a unique nearest heavy neighbor.
        distances = sorted((np.linalg.norm(xyz[other.index] - xyz[atom.index]), other.name)
                           for other in atoms if other.element is not None and other.element != app.element.hydrogen)
        if distances and distances[0][0] <= 1.35 and distances[0][1] in counts:
            if len(distances) == 1 or distances[1][0] - distances[0][0] > 0.1:
                counts[distances[0][1]].append(atom.name)
    return counts


def _coordinated_state(parent, contacts):
    direct = [contact for contact in contacts if contact["supports_state_assignment"]]
    matching = set(contact["donor"] for contact in direct) & _ATOM_NAMES[parent]
    if parent == "CYS" and any(contact["metal"] in _THIOLATE_METALS and contact["donor"] == "SG" for contact in direct):
        return "CYM", "direct_metal_thiolate_geometry"
    if parent == "HIS" and matching == {"ND1", "NE2"}:
        return None, "both_imidazole_nitrogens_coordinate"
    if parent == "HIS" and matching:
        return "HIE" if "ND1" in matching else "HID", "coordinating_imidazole_nitrogen_unprotonated"
    if parent in {"ASP", "GLU"}:
        for metal in {row["metal_atom_index"] for row in direct}:
            if {row["donor"] for row in direct if row["metal_atom_index"] == metal} >= _ATOM_NAMES[parent]:
                return parent, "bidentate_metal_carboxylate"
    return None, None


def plan_protonation(
    topology: app.Topology,
    positions,
    *,
    ph: float = 7.0,
    method: str = "model",
    overrides: Mapping[str, str] | None = None,
    metal_contacts=(),
    bonded_contacts=(),
) -> ProtonationPlan:
    """Assign evidence-backed variants, leaving connectivity and atom positions untouched."""
    if not isfinite(ph) or method not in ("model", "propka"):
        raise ValueError("protonation needs a finite pH and method 'model' or 'propka'")
    overrides = {} if overrides is None else overrides
    if not isinstance(overrides, Mapping) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in overrides.items()):
        raise ValueError("protonation overrides must map exact 'CHAIN:RESIDUE' labels to protonation states")
    xyz = np.asarray(positions.value_in_unit(unit.angstrom), dtype=float)
    atoms = list(topology.atoms())
    if xyz.shape != (len(atoms), 3) or not np.isfinite(xyz).all():
        raise ValueError("protonation requires one finite Cartesian position per OpenMM atom")
    residues = list(topology.residues())
    neighbors = defaultdict(list)
    for bond in topology.bonds():
        neighbors[bond.atom1].append(bond.atom2)
        neighbors[bond.atom2].append(bond.atom1)
    pka, duplicate = _predict_pka(topology, positions, ph) if method == "propka" else ({}, [])
    bonded = {tuple(sorted(edge)) for edge in bonded_contacts}
    contacts = _contact_data(atoms, xyz, metal_contacts, bonded)
    variants = [None] * len(residues)
    sites = []
    warnings = [{"code": "ambiguous_propka_group", "residue_index": i, "type": group} for i, group in duplicate]
    used_overrides = set()
    for residue in residues:
        parent, named = _ALIASES.get(residue.name, (residue.name, None))
        if parent not in _PKA:
            continue
        key = _residue_key(residue)
        explicit = overrides.get(key)
        if explicit is not None:
            if key in used_overrides:
                raise ValueError(f"ambiguous protonation override {key!r}")
            used_overrides.add(key)
            explicit = _ALIASES.get(explicit.upper(), (None, explicit.upper()))[1]
            if explicit not in _ALLOWED[parent]:
                raise ValueError(f"{key}: illegal protonation variant {explicit!r} for {parent}")
        atoms_in_residue = list(residue.atoms())
        observed = _observed_hydrogens(atoms_in_residue, residue, parent, neighbors, xyz)
        case_pka = pka.get(residue.index, {}).get(parent)
        effective = _PKA[parent] if case_pka is None else case_pka
        state = _STATES[parent][int(ph >= effective)]
        reason = "solution_reference_pka" if case_pka is None else "environment_pka"
        coordination = contacts[residue.index]
        metal_state, metal_evidence = _coordinated_state(parent, coordination)
        disulfide = parent == "CYS" and any(
            partner.residue != residue and partner.element == app.element.sulfur
            for atom in atoms_in_residue if atom.name == "SG" for partner in neighbors[atom]
        )
        external = [atom.name for atom in atoms_in_residue if atom.name in _ATOM_NAMES[parent]
                    and any(other.residue != residue and other.element is not None
                            and not gemmi.Element(other.element.atomic_number).is_metal for other in neighbors[atom])]
        if external and not disulfide:
            if explicit is not None:
                raise ValueError(f"{key}: a covalently modified titratable group requires a matching explicit state template")
            sites.append({**_site(residue), "state": "covalently_modified", "method": "explicit_bond_graph",
                          "protected_heavy_atoms": external, "metal_evidence": coordination})
            continue
        if disulfide:
            if explicit not in (None, "CYX") or named not in (None, "CYX"):
                raise ValueError(f"{key}: declared state conflicts with the disulfide bond")
            state, reason = "CYX", "explicit_disulfide"
        elif explicit is not None or named is not None:
            state, reason = (explicit, "user_override") if explicit is not None else (named, "residue_name")
            if metal_state is not None and state != metal_state:
                warnings.append({"code": "declared_state_conflicts_with_metal_evidence", **_site(residue),
                                 "declared": state, "coordination_suggested": metal_state})
        elif metal_state is not None:
            state, reason = metal_state, metal_evidence
        elif metal_evidence is not None:
            raise ValueError(f"{key}: both imidazole nitrogens coordinate. Supply a site-specific state and template")
        elif parent == "HIS" and observed.get("ND1") and observed.get("NE2"):
            state, reason = "HIP", "two_observed_ring_hydrogens"
        elif parent == "HIS" and state != "HIP" and observed.get("ND1"):
            state, reason = "HID", "observed_ring_hydrogen"
        elif parent in {"ASP", "GLU", "CYS", "TYR"} and any(observed.values()):
            state, reason = _STATES[parent][0], "observed_proton"
        elif parent == "LYS" and len(observed.get("NZ", ())) == 3:
            state, reason = "LYS", "three_observed_amine_hydrogens"

        if state == "CYX" and not disulfide:
            raise ValueError(f"{key}: CYX requires a disulfide bond. CYM denotes a free thiolate")
        expected = _HYDROGEN_COUNTS.get(state, {})
        conflict = {name: names for name, names in observed.items() if name in expected and len(names) > expected[name]}
        if conflict:
            raise ValueError(f"{key}: {state} would remove deposited protons {conflict}; resolve the structural state first")
        blocked = state in {"TYM", "ARN"}
        if blocked:
            warnings.append({"code": "requires_custom_protonation_template", **_site(residue), "state": state})
        # CYX specifies absence of an S–H bond to Modeller. The physical
        # distinction between CYM and CYX remains in the graph and state report.
        variant = "CYX" if state == "CYM" else state if parent not in {"TYR", "ARG"} else None
        variants[residue.index] = variant
        sites.append({
            **_site(residue), "state": state, "variant": variant, "method": reason, "reference_pka": _PKA[parent],
            "predicted_pka": case_pka, "pka_used": effective, "close_to_pka": abs(ph - effective) <= 0.5,
            "observed_titratable_hydrogens": observed, "expected_hydrogens_by_parent": expected,
            "sidechain_formal_charge_e": _CHARGES.get(state, 0),
            "template_required": blocked, "metal_evidence": coordination,
        })
    if unmatched := overrides.keys() - used_overrides:
        raise ValueError(f"protonation overrides refer to unselected or unsupported residues: {sorted(unmatched)}")
    termini = [{**_site(residues[i]), "site": kind, "predicted_pka": value}
               for i, values in sorted(pka.items()) for kind, value in values.items() if kind in {"N+", "C-"}]
    return ProtonationPlan(tuple(variants), {
        "schema_version": 1, "ph": ph, "method": method, "propka_version": version("propka") if method == "propka" else None,
        "sites": sites, "terminal_pka_predictions": termini, "diagnostics": warnings,
    })


def add_planned_hydrogens(modeller: app.Modeller, plan: ProtonationPlan, *, platform=None) -> dict:
    """Apply the selected states and verify that all deposited atoms were retained."""
    residues = list(modeller.topology.residues())
    if len(residues) != len(plan.variants):
        raise ValueError("protonation variant plan does not match the supplied topology")
    blocked = [row for row in plan.report["sites"] if row.get("template_required")]
    if blocked:
        raise ValueError("the requested pH needs a custom template for " + ", ".join(
            f"{row['chain']}:{row['residue']} {row['state']}" for row in blocked))
    def observed_positions():
        xyz = modeller.positions.value_in_unit(unit.angstrom)
        return {(atom.residue.index, atom.name, atom.element): xyz[atom.index]
                for atom in modeller.topology.atoms()}

    original_positions = observed_positions()
    original = original_positions.keys()
    aliases = {residue.index: residue.name for residue in residues if residue.name in _ALIASES}
    for index, name in aliases.items():
        residues[index].name = _ALIASES[name][0]
    try:
        variants = modeller.addHydrogens(pH=plan.report["ph"], variants=list(plan.variants), platform=platform)
    finally:
        for index, name in aliases.items():
            residues[index].name = name
    current = list(modeller.topology.residues())
    for index, name in aliases.items():
        current[index].name = name
    protected = {(row["residue_index"], name) for row in plan.report["sites"]
                 for name in row.get("protected_heavy_atoms", ())}
    unverified = []
    for first, second in modeller.topology.bonds():
        if second.element == app.element.hydrogen:
            first, second = second, first
        if (first.element == app.element.hydrogen and first.residue == second.residue
            and (second.residue.index, second.name) in protected
            and (first.residue.index, first.name, first.element) not in original):
            unverified.append(first)
    if unverified:
        modeller.delete(unverified)
    final_positions = observed_positions()
    final = final_positions.keys()
    if missing := original - final:
        raise ValueError(f"planned hydrogen assignment removed observed atoms {sorted((i, name) for i,name,_ in missing)}")
    displacement = max((float(np.linalg.norm(np.asarray(final_positions[key]) - np.asarray(xyz)))
                        for key, xyz in original_positions.items()), default=0.)
    if displacement > 1e-6:
        raise ValueError(f"OpenMM moved observed atoms by up to {displacement:g} Å during hydrogen placement")
    hydrogen_counts = defaultdict(int)
    for first, second in modeller.topology.bonds():
        if second.element == app.element.hydrogen:
            first, second = second, first
        if first.element == app.element.hydrogen and first.residue == second.residue:
            hydrogen_counts[(second.residue.index, second.name)] += 1
    for row in plan.report["sites"]:
        expected = row.get("expected_hydrogens_by_parent", {})
        for name, count in expected.items():
            if hydrogen_counts[(row["residue_index"], name)] != count:
                raise ValueError(f"{row['chain']}:{row['residue']} model failed to realize its {row['state']} state at {name}")
    return {**plan.report, "applied_openmm_variants": variants,
            "discarded_unverified_generated_linker_hydrogens": len(unverified),
            "maximum_observed_atom_displacement_angstrom": displacement,
            "added_hydrogens": [{**_site(current[i]), "atom": name} for i, name, element in sorted(
                final-original, key=lambda row: (row[0], row[1])
            ) if element == app.element.hydrogen]}


