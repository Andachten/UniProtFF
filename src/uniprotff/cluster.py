"""Create a chemically complete QM cluster and map it to the source structure."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from itertools import combinations
from math import dist, isfinite
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import Lipinski
from scipy.spatial import cKDTree

from .chemistry import Inventory, Residue, Site, _index_overrides, _inventory, _peptide_pair
from .components import (
    Component, TemplateAtom, _RDKIT_ORDERS, inferred_component, match_ccd_component, protein_component, smiles_component,
)
from .structures import ResidueId


_BACKBONE = frozenset(("N", "CA", "C", "O", "OXT"))
_WATER = Component("HOH", "", None, {"O": TemplateAtom("O", aliases=("OW", "OH2"))}, (), "water chemical template")
_HALIDES = frozenset(("F", "Cl", "Br", "I"))
_CONJUGATED_ROTORS = Chem.MolFromSmarts("[C;$(C=[O,S,N])]-[N,O,S]")
_PROTONATION_STATES = {
    "ASP": "ASP", "ASH": "ASH", "GLU": "GLU", "GLH": "GLH", "CYS": "CYS",
    "CYM": "CYM", "CYX": "CYX", "LYS": "LYS", "LYN": "LYN",
    "HID": "HID", "HSD": "HID", "HIE": "HIE", "HSE": "HIE", "HIP": "HIP", "HSP": "HIP",
    "ARG": "ARG", "ARN": "ARN", "TYR": "TYR", "TYM": "TYM",
}
_VARIANT_PARENTS = {
    "ASP": {"ASP", "ASH"}, "GLU": {"GLU", "GLH"}, "CYS": {"CYS", "CYM", "CYX"},
    "LYS": {"LYS", "LYN"}, "HIS": {"HID", "HIE", "HIP"},
    "ARG": {"ARG", "ARN"}, "TYR": {"TYR", "TYM"},
}
_PHOSPHO_AMINO_ACIDS = frozenset(("SEP", "TPO", "PTR"))


@dataclass
class ClusterAtom:
    name: str
    element: str
    position_angstrom: tuple[float, float, float]
    role: str
    residue: dict
    source: dict | None
    formal_charge: int = 0
    explicit_h_count: int = 0
    construction: str | None = None
    cap_group: str | None = None
    parent_qm_index: int | None = None
    radical_electrons: int = 0


class _Cluster:
    def __init__(self, inventory: Inventory):
        self.inventory = inventory
        self.atoms: list[ClusterAtom] = []
        self.bonds: dict[tuple[int, int], dict] = {}
        self.mapped: dict[int, int] = {}
        self.cap_groups: list[dict] = []
        self.warnings: list[dict] = []

    def add(self, atom: ClusterAtom) -> int:
        index = len(self.atoms)
        if atom.source is not None:
            source_index = atom.source["model_atom_index"]
            if source_index in self.mapped:
                raise ValueError(f"source model atom {source_index} was selected more than once")
            self.mapped[source_index] = index
        self.atoms.append(atom)
        return index

    def add_site(self, site: Site, role: str, atom: TemplateAtom, *, name: str | None = None,
                 residue: dict | None = None, cap_group: str | None = None) -> int:
        return self.add(ClusterAtom(
            name or site.name, site.element, site.position, role,
            residue or asdict(self.inventory.residues[site.residue_index].identity),
            self.inventory.source(site), atom.formal_charge, atom.explicit_h_count, cap_group=cap_group,
            radical_electrons=atom.radical_electrons,
        ))

    def bond(self, first: int, second: int, order: float, kind: str, source: str, confidence: str,
             *, subtype: str | None = None) -> None:
        key = tuple(sorted((first, second)))
        self.bonds[key] = {"atoms": list(key), "order": order, "kind": kind,
                           "source": source, "confidence": confidence}
        if subtype is not None:
            self.bonds[key]["subtype"] = subtype

    def warn(self, code: str, message: str, **data: object) -> None:
        self.warnings.append({"code": code, "message": message, **data})


def _key(residue: Residue) -> str:
    identification = residue.identity
    return f"{identification.chain}:{identification.residue}:{identification.resname}"


def _selection(inventory: Inventory, core: int) -> tuple[set[int], dict, dict]:
    preceding = {}
    following = {}
    neighbors = defaultdict(set)
    for link in inventory.connections:
        first, second = inventory.sites[link.first], inventory.sites[link.second]
        if first.residue_index == second.residue_index:
            continue
        ordinary = link.peptide and _peptide_pair(first, second, inventory.residues, adjacent=True)
        if link.peptide:
            carbon, nitrogen = (first, second) if first.name == "C" else (second, first)
            if carbon.residue_index in following or nitrogen.residue_index in preceding:
                raise ValueError("ambiguous peptide backbone. Resolve duplicate C–N assignments with link overrides")
            following[carbon.residue_index] = (carbon, nitrogen)
            preceding[nitrogen.residue_index] = (carbon, nitrogen)
        if not ordinary:
            neighbors[first.residue_index].add(second.residue_index)
            neighbors[second.residue_index].add(first.residue_index)

    selected = set()
    queue = deque([core])
    while queue:
        group = queue.popleft()
        if group in selected:
            continue
        selected.add(group)
        queue.extend(sorted(neighbors[group] - selected))
        # Fill any single-residue gaps so separate caps cannot reuse the same observed CA.
        for candidate in sorted(preceding.keys() & following.keys() - selected):
            left = preceding[candidate][0].residue_index
            right = following[candidate][1].residue_index
            if {left, right} <= selected:
                queue.append(candidate)
    return selected, preceding, following


def _template(graph: _Cluster, residue: Residue, index: int, core: int, smiles: str | None,
              overrides: dict, selected: set[int], charge: int | None) -> Component:
    name = residue.identity.resname
    components = overrides.get("components", {})
    specification = (smiles if index == core else None) or components.get(_key(residue), components.get(name))
    if specification is not None:
        custom = smiles_component(name, list(residue.sites), specification)
        if not residue.peptide:
            return custom
        required = {frozenset(("N", "CA")), frozenset(("CA", "C")), frozenset(("C", "O"))}
        if not required <= {frozenset((first, second)) for first, second, _ in custom.bonds}:
            raise ValueError(f"{_key(residue)}: the SMILES mapping must preserve the peptide backbone")
        return Component(name, "PEPTIDE LINKING", residue.parent, custom.atoms, custom.bonds, custom.source)
    expected = graph.inventory.library.lookup(name)
    if expected and expected.atoms and (not residue.peptide or protein_component(name) is None):
        if not residue.peptide:
            mapped = _site_names(residue, expected)
            known = {label for label, atom in expected.atoms.items() if atom.element != "H"}
            observed = {label for label, atom in mapped.items() if atom.element != "H"}
            if observed != known:
                return match_ccd_component(expected, list(residue.sites))
        return expected
    if residue.peptide:
        standard = protein_component(name)
        if standard is None:
            raise ValueError(f"{_key(residue)}: a noncanonical peptide needs a named CCD definition")
        return standard
    if residue.category == "water":
        return _WATER
    if len(residue.sites) == 1:
        site = residue.sites[0]
        if site.metal or site.element in _HALIDES or site.formal_charge:
            formal = site.formal_charge or (-1 if site.element in _HALIDES else 0)
            return Component(name, "", None, {site.name: TemplateAtom(site.element, formal)}, (), "monatomic ion")
    reference = sum(site.formal_charge for site in residue.sites)
    guess = charge if len(selected) == 1 and charge is not None else reference
    graph.warn("coordinate_bond_order", "Coordinate bond-order assignment assumes the supplied or deposited formal charge",
               residue=_key(residue), assumed_charge=guess)
    return inferred_component(name, list(residue.sites), guess)


def _compact_residues(inventory: Inventory, selected: set[int], core: int, templates: dict,
                      preceding: dict, following: dict) -> set[int]:
    contacted = defaultdict(set)
    for link in inventory.connections:
        if not link.peptide:
            for index in (link.first, link.second):
                site = inventory.sites[index]
                contacted[site.residue_index].add(site.name)
    compact = set()
    for index in selected - {core}:
        residue = inventory.residues[index]
        if not residue.peptide or not contacted[index] or contacted[index] & _BACKBONE:
            continue
        if index in preceding and preceding[index][0].residue_index in selected:
            continue
        if index in following and following[index][1].residue_index in selected:
            continue
        template = templates[index]
        cross = {
            (frozenset((first, second)), order)
            for first, second, order in template.bonds
            if template.atoms[first].element != "H" and template.atoms[second].element != "H"
            and ((first in _BACKBONE) != (second in _BACKBONE))
        }
        if cross == {(frozenset(("CA", "CB")), 1.0)}:
            compact.add(index)
    return compact


def _site_names(residue: Residue, component: Component) -> dict[str, Site]:
    aliases = {}
    for name, atom in component.atoms.items():
        for alias in atom.aliases:
            aliases.setdefault(alias, name)
    sites = {}
    for site in residue.sites:
        name = site.name if site.name in component.atoms else aliases.get(site.name, site.name)
        if name in sites:
            raise ValueError(f"{_key(residue)}: ambiguous atom name {name}")
        sites[name] = site
    return sites


def _hydrogen_parents(sites: dict[str, Site], component: Component) -> dict[str, str]:
    named = {}
    for first, second, _ in component.bonds:
        if component.atoms[first].element == "H":
            first, second = second, first
        if component.atoms[second].element == "H" and component.atoms[first].element != "H":
            named[second] = first
    heavy = {name: site for name, site in sites.items() if site.element != "H"}
    parents = {}
    for name, site in sites.items():
        if site.element != "H":
            continue
        parent = named.get(name)
        if parent in heavy:
            parents[name] = parent
            continue
        nearest = sorted((dist(site.position, atom.position), label) for label, atom in heavy.items())
        if nearest and 0.58 <= nearest[0][0] <= 1.65 and (len(nearest) == 1 or nearest[1][0] - nearest[0][0] > 0.09):
            parents[name] = nearest[0][1]
        else:
            raise ValueError(f"cannot identify a unique heavy parent of observed hydrogen {site.index}")
    return parents


def _residue_states(residue: Residue, component: Component, hydrogens: dict, coordinated: set,
                    linked: set, override: str | None, ph: float) -> tuple[dict[str, int], dict[str, int], str]:
    charges = {name: atom.formal_charge for name, atom in component.atoms.items()}
    explicit_h = {name: atom.explicit_h_count for name, atom in component.atoms.items()}
    variant = _PROTONATION_STATES.get(override or residue.identity.resname)
    parent = residue.parent
    if override is not None and variant not in _VARIANT_PARENTS.get(parent, set()):
        raise ValueError(f"{_key(residue)}: unsupported protonation variant {override!r}")
    observed = set(hydrogens.values())
    if parent == "ASP" and "OD2" in charges and component.name == "ASP":
        charges["OD2"] = -int((variant == "ASP" and override is not None) or
                              (variant != "ASH" and "OD2" not in observed | linked and ph >= 3.9))
    if parent == "GLU" and "OE2" in charges and component.name == "GLU":
        charges["OE2"] = -int((variant == "GLU" and override is not None) or
                              (variant != "GLH" and "OE2" not in observed | linked and ph >= 4.3))
    if parent == "LYS" and "NZ" in charges and component.name == "LYS":
        charges["NZ"] = int((variant == "LYS" and override is not None) or
                             (variant != "LYN" and "NZ" not in linked and ph <= 10.5 and
                              ("NZ" not in coordinated or sum(atom == "NZ" for atom in hydrogens.values()) >= 3)))
    if parent == "ARG" and "NH2" in charges and component.name == "ARG":
        charges["NH2"] = int("NH2" not in linked and (variant == "ARG" if override else ph <= 12.5))
    if parent == "TYR" and "OH" in charges and component.name == "TYR":
        charges["OH"] = -int("OH" not in observed | linked and (
            variant == "TYM" if override else (ph >= 10.1 or "OH" in coordinated)
        ))
    if parent == "CYS" and "SG" in charges and component.name == "CYS":
        charges["SG"] = -int("SG" not in linked and (variant == "CYM" or
                             ("SG" not in observed and variant != "CYX" and override is None and
                              ("SG" in coordinated or ph >= 8.3))))
    if parent == "HIS" and component.name == "HIS":
        if variant is None:
            if {"ND1", "NE2"} <= observed:
                variant = "HIP"
            elif "NE2" in coordinated | linked or "ND1" in observed:
                variant = "HID"
            elif "ND1" in coordinated | linked or "NE2" in observed:
                variant = "HIE"
            else:
                variant = "HIP" if ph < 6.0 else "HIE"
        if variant not in {"HID", "HIE", "HIP"}:
            raise ValueError(f"{_key(residue)}: histidine requires HID, HIE or HIP")
        explicit_h["ND1"] = int(variant in {"HID", "HIP"} and "ND1" not in linked)
        explicit_h["NE2"] = int(variant in {"HIE", "HIP"} and "NE2" not in linked)
        charges["ND1"] = int(variant == "HIP" and "ND1" not in linked)
    if component.name in _PHOSPHO_AMINO_ACIDS:
        _phosphate_charges(component, charges, observed, ph)
    method = (variant if parent not in {"ARG", "TYR"} or override else None) or (
        "reference pKa and connectivity" if component.source.startswith("RDKit amino") else "template formal state"
    )
    return charges, explicit_h, method


def _phosphate_charges(component: Component, charges: dict, observed: set, ph: float) -> None:
    heavy = defaultdict(list)
    for first, second, order in component.bonds:
        if component.atoms[first].element != "H" and component.atoms[second].element != "H":
            heavy[first].append((second, order))
            heavy[second].append((first, order))
    acidic_oxygen = sorted(
        name for name, neighbors in heavy.items()
        if component.atoms[name].element == "O" and len(neighbors) == 1
        and component.atoms[neighbors[0][0]].element == "P" and neighbors[0][1] == 1.0
    )
    number_deprotonated = int(ph >= 2.0) + int(ph >= 6.0)
    for offset, name in enumerate(acidic_oxygen):
        charges[name] = -int(offset < number_deprotonated and name not in observed)


def _unit(vector: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vector)
    if length < 1e-8:
        raise ValueError("degenerate source coordinates at the capping boundary")
    return vector / length


def _terminal_oxygen(carbon: ClusterAtom, alpha: ClusterAtom, oxygen: ClusterAtom, charge: int) -> tuple:
    center = np.asarray(carbon.position_angstrom)
    alpha_direction = _unit(np.asarray(alpha.position_angstrom) - center)
    oxygen_direction = _unit(np.asarray(oxygen.position_angstrom) - center)
    return tuple(float(value) for value in center - _unit(alpha_direction + oxygen_direction) * (1.25 if charge else 1.32))


def _bound_atom_names(inventory: Inventory, index: int) -> tuple[set[str], set[str], set[str]]:
    coordinated, linked, isopeptide = set(), set(), set()
    for bond in inventory.connections:
        first, second = inventory.sites[bond.first], inventory.sites[bond.second]
        if first.residue_index == second.residue_index:
            continue
        site = first if first.residue_index == index else second
        if site.residue_index != index:
            continue
        if bond.kind == "coordination":
            coordinated.add(site.name)
        elif not bond.peptide:
            linked.add(site.name)
            if bond.isopeptide is not None and site.index in bond.isopeptide:
                isopeptide.add(site.name)
    return coordinated, linked, isopeptide


def _assemble_residue(graph: _Cluster, index: int, role: str, component: Component, compact: bool,
                      preceding: dict, following: dict, overrides: dict, ph: float, atom_charges: dict,
                      decision: dict | None = None) -> dict:
    inventory = graph.inventory
    residue = inventory.residues[index]
    identity = asdict(residue.identity)
    sites = _site_names(residue, component)
    parents = _hydrogen_parents(sites, component)
    coordinated, linked, isopeptide = _bound_atom_names(inventory, index)
    variant = overrides.get("protonation", {}).get(_key(residue))
    if decision and decision["state"] != "covalently_modified":
        variant = decision["state"]
    charges, explicit_h, state = _residue_states(residue, component, parents, coordinated, linked, variant, ph)
    if "C" in isopeptide and (index in following or "OXT" in sites):
        raise ValueError(f"{_key(residue)}: the isopeptide acyl carbon already has a backbone N or OXT neighbor")
    if "NZ" in isopeptide:
        if sites["NZ"].formal_charge or variant == "LYS" or sum(parent == "NZ" for parent in parents.values()) > 1:
            raise ValueError(f"{_key(residue)}: isopeptide NZ must be neutral and have at most one observed hydrogen")
        charges["NZ"] = explicit_h["NZ"] = 0
        state = "neutral lysine epsilon amide"
    bound_carboxyl = index in following or "C" in isopeptide
    excluded = set(_BACKBONE) if compact else set()
    if residue.peptide and bound_carboxyl:
        excluded.add("OXT")
    required = {name for name, atom in component.atoms.items() if atom.element != "H"} - excluded
    missing = required - sites.keys()
    if residue.peptide and not bound_carboxyl:
        missing -= {"OXT"}
    if missing:
        raise ValueError(f"{_key(residue)}: missing heavy atoms required by {component.source}: {', '.join(sorted(missing))}")
    unexpected = {name for name, site in sites.items() if site.element != "H" and name not in required | excluded}
    if unexpected:
        raise ValueError(f"{_key(residue)}: heavy atoms absent from the chemical template: {', '.join(sorted(unexpected))}")
    if residue.peptide and not compact:
        if index not in preceding:
            charges["N"] = int(ph <= 8.0)
        if not bound_carboxyl:
            charges["OXT"] = -int((ph >= 3.3 or "OXT" in coordinated) and "OXT" not in parents.values())
    indices = {}
    for name, site in sorted(sites.items(), key=lambda item: item[1].index):
        if site.element == "H" or name in excluded:
            continue
        atom = component.atoms[name]
        if atom.element != site.element:
            raise ValueError(f"{_key(residue)}:{name}: observed and template atom elements disagree")
        oxidation = inventory.metals.get(site.index, {}).get("oxidation_state")
        assigned = (site.formal_charge or charges.get(name, 0)) if oxidation is None else oxidation
        assigned = atom_charges.get(site.index, assigned)
        assigned_atom = TemplateAtom(site.element, assigned, explicit_h.get(name, 0),
                                     radical_electrons=atom.radical_electrons)
        indices[name] = graph.add_site(site, role, assigned_atom, name=name)
    terminal_oxygen = residue.peptide and not compact and not bound_carboxyl and "OXT" not in indices
    if terminal_oxygen:
        carboxyl = (graph.atoms[indices[name]] for name in ("C", "CA", "O"))
        coordinates = _terminal_oxygen(*carboxyl, charges["OXT"])
        indices["OXT"] = graph.add(ClusterAtom("OXT", "O", coordinates, role, identity, None, charges["OXT"],
                                               construction="free C-terminal carboxyl oxygen",
                                               parent_qm_index=indices["C"]))
        graph.warn("terminal_oxygen_added", "A missing terminal carboxyl oxygen was reconstructed in the carbonyl plane",
                   residue=_key(residue))
    for first, second, order in component.bonds:
        if first in indices and second in indices:
            if order not in _RDKIT_ORDERS:
                raise ValueError(f"{_key(residue)}: unsupported bond order in {component.source}")
            graph.bond(indices[first], indices[second], order, "covalent", component.source, "template")
    if terminal_oxygen and tuple(sorted((indices["C"], indices["OXT"]))) not in graph.bonds:
        graph.bond(indices["C"], indices["OXT"], 1.0, "covalent", "terminal carboxyl valence", "inferred")
    limits = {name: 0 for name in ("OD2", "OE2", "SG", "OH", "OXT") if charges.get(name, 0) < 0}
    if variant is not None or residue.identity.resname in _PROTONATION_STATES.keys() - {"ASP", "GLU", "CYS", "LYS"}:
        if residue.parent == "HIS":
            limits.update({name: explicit_h[name] for name in ("ND1", "NE2")})
        if residue.parent == "LYS" and charges.get("NZ") == 0:
            limits["NZ"] = 2
    retained = defaultdict(int)
    for name, parent in parents.items():
        if parent not in indices:
            continue
        hydrogen = sites[name]
        if parent in limits and retained[parent] >= limits[parent]:
            graph.warn("protonation_removed_hydrogen", "The selected formal state replaced an observed hydrogen",
                       model_atom_index=hydrogen.index, atom=hydrogen.name)
            continue
        retained[parent] += 1
        child = graph.add_site(hydrogen, role, TemplateAtom("H"))
        index_parent = indices[parent]
        graph.atoms[index_parent].explicit_h_count = max(0, graph.atoms[index_parent].explicit_h_count - 1)
        graph.atoms[child].parent_qm_index = index_parent
        graph.bond(index_parent, child, 1.0, "covalent", "observed hydrogen connectivity", "observed")
    return {"residue": identity, "component_source": component.source, "protonation_rule": state,
            "fragment": "sidechain" if compact else "whole_residue", "indices": indices,
            **({"protonation_decision": decision} if decision is not None else {})}


def _boundary_cap(graph: _Cluster, index: int, kind: str, atoms: list[Site], attached: int) -> None:
    residue = graph.inventory.residues[index]
    group = f"{kind}:{_key(residue)}"
    capres = {**asdict(residue.identity), "resname": kind}
    names = ("C", "O", "CH3") if kind == "ACE" else ("N", "CH3", "CH32")
    ids = [
        graph.add_site(site, "cap", TemplateAtom(site.element), name=name, residue=capres, cap_group=group)
        for name, site in zip(names, atoms)
    ]
    graph.bond(attached, ids[0], 1.0, "covalent", f"{kind} attachment", "generated")
    for offset, cap in enumerate(ids[1:], start=1):
        graph.bond(ids[0], cap, 2.0 if kind == "ACE" and offset == 1 else 1.0, "covalent", f"{kind} template", "generated")
    graph.cap_groups.append({
        "id": group, "type": kind if len(atoms) < 3 or kind == "ACE" else "dimethylamide",
        "attachment_qm_index": attached, "cap_anchor_qm_index": ids[0],
        "source_residue": asdict(graph.inventory.residues[atoms[0].residue_index].identity),
    })


def _add_caps(graph: _Cluster, selected: set, compact: set, preceding: dict, following: dict) -> dict[int, dict]:
    backbone = {}
    for index in sorted(selected):
        residue = graph.inventory.residues[index]
        if not residue.peptide:
            continue
        active = {site.name: site for site in residue.sites}
        if index in compact:
            anchor = active["CB"]
            if "CA" not in active:
                raise ValueError(f"{_key(residue)}: sidechain capping needs the observed CA direction")
            group = f"link-H:{_key(residue)}"
            attached = graph.mapped[anchor.index]
            vector = np.asarray(active["CA"].position) - anchor.position
            xyz = tuple(float(value) for value in np.asarray(anchor.position) + 1.09 * _unit(vector))
            cap_index = graph.add(ClusterAtom("HLC", "H", xyz, "cap", asdict(residue.identity), None,
                                             construction="CA–CB boundary hydrogen", cap_group=group,
                                             parent_qm_index=attached))
            graph.bond(attached, cap_index, 1.0, "covalent", "sidechain link hydrogen", "generated")
            graph.cap_groups.append({"id": group, "type": "link_hydrogen", "attachment_qm_index": attached,
                                     "cap_anchor_qm_index": cap_index, "source_residue": asdict(residue.identity)})
            continue
        torsions = {}
        previous = preceding.get(index)
        if previous is not None:
            prev_c, current_n = previous
            neighbor_index = prev_c.residue_index
            if neighbor_index not in selected:
                sites = {site.name: site for site in graph.inventory.residues[neighbor_index].sites}
                if "O" not in sites:
                    for alias in ("OT1", "O1"):
                        if alias in sites:
                            sites["O"] = sites[alias]
                            break
                if not {"C", "O", "CA"} <= sites.keys():
                    raise ValueError(f"{_key(residue)}: preceding residue needs C, O, CA for an ACE cap")
                _boundary_cap(graph, index, "ACE", [sites[name] for name in ("C", "O", "CA")], graph.mapped[current_n.index])
            torsions["phi"] = [graph.mapped[prev_c.index]] + [graph.mapped[active[name].index] for name in ("N", "CA", "C")]
        next_peptide = following.get(index)
        if next_peptide is not None:
            current_c, next_n = next_peptide
            neighbor_index = next_n.residue_index
            if neighbor_index not in selected:
                neighbor = graph.inventory.residues[neighbor_index]
                sites = {site.name: site for site in neighbor.sites}
                names = ("N", "CA", "CD") if neighbor.parent == "PRO" else ("N", "CA")
                if not set(names) <= sites.keys():
                    raise ValueError(f"{_key(residue)}: following residue lacks the backbone cap atoms")
                _boundary_cap(graph, index, "NME", [sites[name] for name in names], graph.mapped[current_c.index])
            torsions["psi"] = [graph.mapped[active[name].index] for name in ("N", "CA", "C")] + [graph.mapped[next_n.index]]
        backbone[index] = torsions
    return backbone


def _chemical_graph(graph: _Cluster) -> Chem.Mol:
    editable = Chem.RWMol()
    conformer = Chem.Conformer(len(graph.atoms))
    for index, record in enumerate(graph.atoms):
        atom = Chem.Atom(record.element)
        atom.SetFormalCharge(record.formal_charge)
        atom.SetNumExplicitHs(record.explicit_h_count)
        atom.SetNumRadicalElectrons(record.radical_electrons)
        atom.SetNoImplicit(record.element == "H" or gemmi.Element(record.element).is_metal or bool(record.radical_electrons))
        atom.SetIntProp("qm_index", index)
        editable.AddAtom(atom)
        conformer.SetAtomPosition(index, record.position_angstrom)
    for bond in graph.bonds.values():
        if bond["kind"] == "coordination":
            continue
        first, second = bond["atoms"]
        order = bond["order"]
        editable.AddBond(first, second, _RDKIT_ORDERS[order])
        if order == 1.5:
            editable.GetAtomWithIdx(first).SetIsAromatic(True)
            editable.GetAtomWithIdx(second).SetIsAromatic(True)
    editable.AddConformer(conformer, assignId=True)
    try:
        Chem.SanitizeMol(editable)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"assembled covalent graph has inconsistent bond orders, valence or protonation: {exc}") from exc
    for atom, record in zip(editable.GetAtoms(), graph.atoms):
        record.formal_charge = atom.GetFormalCharge()
        if not gemmi.Element(record.element).is_metal:
            record.radical_electrons = atom.GetNumRadicalElectrons()
    for bond in editable.GetBonds():
        first, second = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        order = bond.GetBondTypeAsDouble()
        assignment = graph.bonds[(first, second)]
        if assignment["order"] != order:
            assignment["template_order"] = assignment["order"]
            assignment["order"] = order
    return editable


def _new_hydrogen_label(parent: str, number: int, total: int, taken: set) -> str:
    if parent in {"N", "O"}:
        prefix = "H"
    elif parent == "OXT":
        prefix = "HXT"
    else:
        prefix = "H" + parent[1:]
    preferred = prefix if total == 1 and prefix != "H" else f"{prefix}{number}"
    if total == 1 and parent == "N":
        preferred = "H"
    if preferred not in taken:
        return preferred
    while f"{prefix}{number}" in taken:
        number += 1
    return f"{prefix}{number}"


def _complete_hydrogens(graph: _Cluster, molecule: Chem.Mol, maximum: int) -> Chem.Mol:
    result = Chem.AddHs(molecule, addCoords=True)
    if result.GetNumAtoms() > maximum:
        raise ValueError(f"capped cluster has {result.GetNumAtoms()} atoms after hydrogen completion, above max_atoms={maximum}")
    conformer = result.GetConformer()
    used = defaultdict(set)
    new = defaultdict(list)
    for record in graph.atoms:
        used[tuple(record.residue.values()) + (record.cap_group,)].add(record.name)
    for index in range(len(graph.atoms), result.GetNumAtoms()):
        (heavy,) = result.GetAtomWithIdx(index).GetNeighbors()
        new[heavy.GetIdx()].append(index)
    labels = {}
    for heavy, hydrogens in new.items():
        atom = graph.atoms[heavy]
        names = used[tuple(atom.residue.values()) + (atom.cap_group,)]
        for number, index in enumerate(hydrogens, start=1):
            name = _new_hydrogen_label(atom.name, number, len(hydrogens), names)
            names.add(name)
            labels[index] = (name, heavy)
    for index in range(len(graph.atoms), result.GetNumAtoms()):
        name, heavy = labels[index]
        atom = graph.atoms[heavy]
        xyz = conformer.GetAtomPosition(index)
        graph.add(ClusterAtom(name, "H", (xyz.x, xyz.y, xyz.z), atom.role, atom.residue, None,
                              construction="RDKit valence completion", cap_group=atom.cap_group, parent_qm_index=heavy))
        graph.bond(index, heavy, 1.0, "covalent", "RDKit valence completion", "generated")
    return result


def _fit_targets(graph: _Cluster, molecule: Chem.Mol, backbone: dict) -> tuple[list, dict]:
    adjacency = defaultdict(set)
    for first, second in graph.bonds:
        adjacency[first].add(second)
        adjacency[second].add(first)

    def active(indices: tuple | list) -> bool:
        roles = {graph.atoms[index].role for index in indices}
        return "core" in roles and "cap" not in roles

    bonds = [list(pair) for pair in sorted(graph.bonds) if active(pair)]
    angles = [
        [first, center, last]
        for center, neighbors in sorted(adjacency.items())
        for first, last in combinations(sorted(neighbors), 2)
        if active((first, center, last))
    ]
    heavy = Chem.RemoveHs(molecule)
    blocked = {tuple(sorted(pair)) for pair in heavy.GetSubstructMatches(_CONJUGATED_ROTORS)}
    torsions = []
    for first, second in heavy.GetSubstructMatches(Lipinski.RotatableBondSmarts):
        if tuple(sorted((first, second))) in blocked:
            continue
        left, right = (heavy.GetAtomWithIdx(index).GetIntProp("qm_index") for index in (first, second))
        if not active((left, right)):
            continue

        def neighbor(center: int, partner: int) -> int | None:
            choices = [index for index in adjacency[center] - {partner}
                       if graph.atoms[index].element != "H" and graph.atoms[index].role != "cap"
                       and graph.bonds[tuple(sorted((index, center)))]["kind"] == "covalent"]
            return min(choices, default=None)

        before, after = neighbor(left, right), neighbor(right, left)
        if before is not None and after is not None and before != after:
            torsions.append([before, left, right, after])
    anchors = [
        index for index, atom in enumerate(graph.atoms)
        if atom.source is not None and atom.role != "cap" and atom.name in _BACKBONE
        and graph.inventory.residues[graph.inventory.sites[atom.source["model_atom_index"]].residue_index].peptide
    ]
    return torsions, {"bonds": bonds, "angles": angles, "torsions": torsions,
                      "backbone_anchors": anchors, "cmap": [backbone] if {"phi", "psi"} <= backbone.keys() else []}


def _electronic_state(graph: _Cluster, charge: int | None, multiplicity: int | None) -> tuple[int, int, dict]:
    metal_states = [graph.inventory.metals[record.source["model_atom_index"]] for record in graph.atoms
                    if record.source is not None and record.source["model_atom_index"] in graph.inventory.metals]
    inferred = sum(atom.formal_charge for atom in graph.atoms)
    if charge is None and any(metal["oxidation_state"] is None for metal in metal_states):
        raise ValueError("the metal oxidation state is unassigned. Provide oxidation_states or a total charge override")
    total = inferred if charge is None else charge
    if total != inferred:
        graph.warn("charge_override_differs_from_graph", "QM charge differs from the sum of template formal charges",
                   inferred_formal_charge=inferred, qm_charge=total)
    electrons = sum(gemmi.Element(atom.element).atomic_number for atom in graph.atoms) - total
    magnetic = [metal for metal in metal_states if metal["recommended_multiplicity"] != 1]
    radical_electrons = sum(atom.radical_electrons for atom in graph.atoms)
    if multiplicity is None and (len(magnetic) + radical_electrons > 1 or
                                 any(metal["recommended_multiplicity"] is None for metal in magnetic)):
        raise ValueError("spin coupling or metal spin is unresolved. Provide an explicit cluster multiplicity")
    if multiplicity is None:
        multiplicity = magnetic[0]["recommended_multiplicity"] if magnetic else 1 + radical_electrons
        if (electrons - (multiplicity - 1)) % 2 and not magnetic:
            multiplicity = 2
            graph.warn("parity_spin_guess", "An odd electron count gave a provisional doublet; verify the electronic state")
        spin_source = "metal geometry and oxidation prior" if magnetic else "electron parity and covalent valence"
    else:
        spin_source = "user override"
    unpaired = multiplicity - 1
    if electrons <= 0 or not 0 <= unpaired <= electrons or (electrons - unpaired) % 2:
        raise ValueError(f"charge {total} and multiplicity {multiplicity} disagree with {electrons} electrons")
    for metal in metal_states:
        if metal["confidence"] == "low" or len(metal["multiplicity_candidates"]) > 1:
            graph.warn("provisional_metal_state", "Review the candidate oxidation and spin states for this metal",
                       model_atom_index=metal["model_atom_index"], element=metal["element"])
    return total, multiplicity, {
        "charge_source": "user override" if charge is not None else "sum of template formal charges",
        "spin_source": spin_source, "formal_charge_sum": inferred, "electron_count": electrons,
        "ligand_radical_electrons": radical_electrons, "metals": metal_states,
    }


def _selected_link_checks(graph: _Cluster, selected: set) -> None:
    inventory = graph.inventory
    ids = {inventory.residues[index].identity for index in selected}
    serials = {site.serial for site in inventory.sites.values() if site.residue_index in selected}
    for item in inventory.unresolved:
        touches = any(
            entry and ResidueId(entry["chain"], entry["residue"], entry["resname"]) in ids
            for entry in (item.get("first"), item.get("second"))
        ) or any(serial in serials for serial in item.get("serials", []))
        if touches:
            raise ValueError(f"selected cluster has an unresolved annotated {item['source']} link: {item['reason']}")
    for bond in inventory.candidates:
        if selected & {inventory.sites[atom].residue_index for atom in (bond.first, bond.second)}:
            message = ("A possible isopeptide bond requires an explicit covalent link"
                       if bond.isopeptide else "Competing covalent-distance contacts require a link override")
            graph.warn("ambiguous_covalent_contact", message,
                       model_atoms=[bond.first, bond.second], distance_angstrom=bond.distance_angstrom)


def _ligand_polar_neighbors(inventory, ligands):
    from .protonation import is_titratable_protein_residue

    sites = [site for residue in inventory.residues if is_titratable_protein_residue(residue.identity.resname)
             for site in residue.sites if site.name not in _BACKBONE and site.element in {"N", "O", "S"}]
    if not sites or not ligands:
        return {}
    tree = cKDTree([site.position for site in sites])
    neighbors = {}
    for index in ligands:
        rows = [(site, sites[match], dist(site.position, sites[match].position))
                for site in inventory.residues[index].sites if site.element in {"N", "O", "S"}
                for match in sorted(tree.query_ball_point(site.position, 3.5))]
        neighbors[index] = [row for row in rows if row[2] >= 2.4]
    return neighbors


def _resolve_ligand_microstate(inventory, index, component, ph, decisions, polar_neighbors, fixed_reason):
    from .microstates import ligand_microstates

    residue = inventory.residues[index]
    sites = _site_names(residue, component)
    names = {site.index: name for name, site in sites.items()}
    hydrogens = Counter(_hydrogen_parents(sites, component).values())
    charges = {name: site.formal_charge for name, site in sites.items() if site.element != "H" and site.formal_charge}
    metals = []
    for edge in inventory.connections:
        endpoints = [inventory.sites[site] for site in (edge.first, edge.second)]
        if endpoints[0].residue_index == endpoints[1].residue_index:
            continue
        first, second = endpoints if endpoints[0].residue_index == index else reversed(endpoints)
        if first.residue_index != index:
            continue
        if edge.kind == "covalent":
            return component, {"status": "template_state", "reason": "cross-residue covalent ligand template"}
        if second.metal:
            constraint = (
                edge.confidence in {"annotated", "user"}
                and 1.55 <= edge.distance_angstrom <= (2.95 if first.element == "S" else 2.65)
            )
            metals.append({
                "atom": names[first.index], "metal": second.element, "partner": inventory.source(second),
                "distance_angstrom": edge.distance_angstrom, "confidence": edge.confidence,
                "source": edge.source, "state_constraint": constraint,
            })
    polar = []
    for atom, partner, distance in polar_neighbors:
        state = decisions.get(partner.residue_index, {})
        expected = state.get("expected_hydrogens_by_parent", {})
        if partner.name in expected:
            polar.append({
                "atom": names[atom.index], "partner": inventory.source(partner),
                "partner_state": state["state"], "partner_role": "donor" if expected[partner.name] else "acceptor",
                "partner_state_evidence": state["method"], "distance_angstrom": distance,
            })
    return ligand_microstates(component, ph=ph, observed_h=dict(hydrogens), observed_charge=charges,
                              metals=metals, polar=polar, fixed_reason=fixed_reason)


def _source_microstates(inventory: Inventory, selected: set[int], environment: set[int], altloc: str | None,
                        ph: float, method: str, overrides: dict) -> dict[int, dict]:
    from .protonation import is_titratable_protein_residue, plan_protonation
    from .topology import _bond_indices, _read_topology

    inspected = selected | environment
    if not any(is_titratable_protein_residue(inventory.residues[index].identity.resname) for index in inspected):
        return {}
    topology, positions, source_records, _, coordination, _ = _read_topology(
        inventory.path, inventory.model_number, None, altloc=altloc,
    )
    atoms_by_source = {source_records[atom.id]["model_atom_index"]: atom for atom in topology.atoms()}
    evidence = {pair: pair for pair in coordination}
    covalent = _bond_indices(topology)
    for link in inventory.connections:
        first, second = (atoms_by_source.get(index) for index in (link.first, link.second))
        if first is None or second is None:
            continue
        pair = tuple(sorted((first.index, second.index)))
        if link.kind == "coordination":
            evidence[pair] = {"atoms": pair, "source": link.source, "confidence": link.confidence}
        if (link.kind == "covalent" and pair not in covalent and first.residue is not second.residue
                and all(inventory.sites[index].residue_index in selected for index in (link.first, link.second))):
            topology.addBond(first, second, order=link.order)
            covalent.add(pair)
    selected_residues = {}
    declared = {}
    for index in sorted(inspected):
        residue = inventory.residues[index]
        if not is_titratable_protein_residue(residue.identity.resname):
            continue
        matches = {atoms_by_source[site.index].residue for site in residue.sites if site.index in atoms_by_source}
        if len(matches) != 1:
            raise ValueError(f"{_key(residue)}: QM and whole-system projections select different source atoms")
        target, = matches
        selected_residues[target.index] = index
        if state := overrides.get("protonation", {}).get(_key(residue)):
            declared[f"{residue.identity.chain}:{residue.identity.residue}"] = state
    plan = plan_protonation(topology, positions, ph=ph, method=method,
                            overrides=declared, metal_contacts=evidence.values())
    return {selected_residues[row["residue_index"]]: row for row in plan.report["sites"]
            if row["residue_index"] in selected_residues}


def build_cluster(path: Path, *, chain_name: str, seqid: str, resname: str | None = None,
                  model_number: int = 1, altloc: str | None = None, ccd_path: Path | None = None,
                  smiles: str | None = None, overrides: dict | None = None, charge: int | None = None,
                  multiplicity: int | None = None, ph: float = 7.0, max_atoms: int = 300,
                  compact_environment: bool = True, protonation_method: str = "auto") -> dict:
    """Build a bounded local QM cluster with zero-based QM and one-based source indices."""
    from .protonation import protonation_method as resolve_protonation_method

    if not isfinite(ph) or not 0 <= ph <= 14:
        raise ValueError("pH must be a finite number between 0 and 14")
    if type(max_atoms) is not int or max_atoms < 1:
        raise ValueError("max_atoms must be a positive integer")
    if charge is not None and type(charge) is not int or multiplicity is not None and type(multiplicity) is not int:
        raise ValueError("charge and multiplicity overrides must be integers")
    overrides = overrides or {}
    inventory = _inventory(Path(path), model_number, altloc, ccd_path, overrides)
    matches = [
        index for index, residue in enumerate(inventory.residues)
        if residue.identity.chain == chain_name and residue.identity.residue == str(seqid)
        and (resname is None or residue.identity.resname == resname)
    ]
    if len(matches) != 1:
        raise ValueError(f"selected residue {chain_name}:{seqid}:{resname or '*'} must identify one residue (found {len(matches)})")
    core = matches[0]
    center = inventory.residues[core]
    if altloc is not None and center.altlocs and altloc not in center.altlocs:
        raise ValueError(f"{_key(center)}: alternate location {altloc!r} is absent")

    graph = _Cluster(inventory)
    selected, preceding, following = _selection(inventory, core)
    _selected_link_checks(graph, selected)
    templates = {index: _template(graph, inventory.residues[index], index, core, smiles, overrides, selected, charge)
                 for index in sorted(selected)}
    compact = _compact_residues(inventory, selected, core, templates, preceding, following) if compact_environment else set()
    atom_charges = _index_overrides(overrides, "formal_charges", inventory.sites)
    method = resolve_protonation_method(protonation_method)
    ligand_indices = {index for index, component in templates.items()
                      if inventory.residues[index].category == "ligand" and component.source.startswith(
                          ("CCD:", "embedded CCD:", "RDKit user SMILES template")
                      )}
    polar_neighbors = _ligand_polar_neighbors(inventory, ligand_indices)
    environment = {site.residue_index for rows in polar_neighbors.values() for _, site, _ in rows}
    decisions = _source_microstates(inventory, selected, environment, altloc, ph, method, overrides)
    ligand_profiles = {}
    for index in sorted(ligand_indices):
        component = templates[index]
        fixed_reason = (
            "explicit ligand SMILES" if component.source == "RDKit user SMILES template"
            else "explicit charge override" if charge is not None or any(
                site.index in atom_charges for site in inventory.residues[index].sites
            ) else None
        )
        templates[index], ligand_profiles[index] = _resolve_ligand_microstate(
            inventory, index, component, ph, decisions, polar_neighbors.get(index, ()), fixed_reason,
        )
    components = {
        index: _assemble_residue(graph, index, "core" if index == core else "environment", templates[index],
                                 index in compact, preceding, following, overrides, ph, atom_charges,
                                 decisions.get(index))
        for index in sorted(selected)
    }

    for index, profile in ligand_profiles.items():
        components[index]["ligand_microstate"] = profile

    for link in inventory.connections:
        if link.first not in graph.mapped or link.second not in graph.mapped:
            continue
        first, second = graph.mapped[link.first], graph.mapped[link.second]
        if graph.atoms[first].element == "H" or graph.atoms[second].element == "H":
            continue
        if inventory.sites[link.first].residue_index == inventory.sites[link.second].residue_index and link.kind == "covalent":
            # CCD/reference chemistry controls intra-residue bond orders unless explicitly overridden.
            if link.source != "user override":
                continue
        graph.bond(first, second, link.order, link.kind, link.source, link.confidence,
                   subtype="isopeptide" if link.isopeptide is not None else None)
        if link.confidence == "low":
            graph.warn("inferred_covalent_link", "Review this cross-residue linkage inferred from geometry",
                       model_atoms=[link.first, link.second], distance_angstrom=link.distance_angstrom)

    backbone = _add_caps(graph, selected, compact, preceding, following).get(core, {})
    if len(graph.atoms) > max_atoms:
        raise ValueError(f"capped cluster has {len(graph.atoms)} atoms before hydrogen completion, above max_atoms={max_atoms}")
    molecule = _complete_hydrogens(graph, _chemical_graph(graph), max_atoms)
    total, spin, electronic_state = _electronic_state(graph, charge, multiplicity)
    torsions, targets = _fit_targets(graph, molecule, backbone)
    for group in graph.cap_groups:
        group["qm_indices"] = [index for index, atom in enumerate(graph.atoms) if atom.cap_group == group["id"]]
    with inventory.path.open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
    return {
        "schema_version": 1,
        "source": str(inventory.path.resolve()), "source_sha256": fingerprint, "model": model_number,
        "residue": asdict(center.identity), "altloc": altloc, "ph": ph,
        "protonation_method": method if decisions else None, "charge": total, "multiplicity": spin,
        "electronic_state": electronic_state, "qm_index_base": 0, "source_index_base": 1,
        "atoms": [{**asdict(atom), "qm_index": index} for index, atom in enumerate(graph.atoms)],
        "bonds": [graph.bonds[key] for key in sorted(graph.bonds)],
        "torsions": torsions, "fit_targets": targets,
        "cap_groups": graph.cap_groups, "components": list(components.values()), "warnings": graph.warnings,
        "atom_map": {"source_to_qm": {str(source): index for source, index in graph.mapped.items()},
                     "qm_to_source": [atom.source["model_atom_index"] if atom.source else None for atom in graph.atoms]},
        "backbone_dihedrals": backbone,
    }
