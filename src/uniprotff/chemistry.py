"""Gemmi-backed structure inventory, covalent links and metal environments."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from math import dist, isfinite
from pathlib import Path

import gemmi

from ._glycan_graph import connection_source
import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from .components import ComponentLibrary, is_known_ptm, standard_parent
from .structures import ResidueId, _altloc, _category, _choose_altloc, _identity, _read_model


_PERIODIC = Chem.GetPeriodicTable()
_COORDINATION_LIMITS = {
    "Li": (2.5, 2.7), "Na": (2.9, 3.1), "K": (3.4, 3.5), "Mg": (2.38, 2.6),
    "Ca": (2.85, 3.0), "Sr": (3.1, 3.2), "Ba": (3.35, 3.5), "Mn": (2.55, 2.75),
    "Fe": (2.55, 2.75), "Co": (2.45, 2.65), "Ni": (2.42, 2.65), "Cu": (2.60, 2.80),
    "Zn": (2.48, 2.7), "Cd": (2.70, 2.9), "Hg": (2.70, 2.9), "Ag": (2.70, 2.9),
}
_IONS = {"Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1, "Mg": 2, "Ca": 2, "Sr": 2,
         "Ba": 2, "Zn": 2, "Cd": 2, "Hg": 2, "Al": 3, "Ag": 1}
_TRANSITION_STATES = {
    "Cr": {3: (4,)}, "Mn": {2: (6,), 3: (5, 3), 4: (4,)},
    "Fe": {2: (5, 1, 3), 3: (6, 2, 4)}, "Co": {2: (4, 2), 3: (1, 5, 3)},
    "Ni": {2: (3, 1), 3: (2, 4)}, "Cu": {1: (1,), 2: (2,)},
}
_DONORS = frozenset(("O", "N", "S", "Se", "Cl", "Br", "F", "I"))
_CROSS_LINK_ELEMENTS = frozenset(("C", "N", "O", "P", "S", "Se"))
_PEPTIDE_BACKBONE = {"N": "N", "CA": "C", "C": "C", "O": "O"}
_PROTONATION_ALIASES = frozenset(("ASH", "CYM", "CYX", "GLH", "HID", "HIE", "HIP", "HSD", "HSE", "HSP", "LYN"))
_ANGLE_REFERENCES = {
    2: {"linear": [180.0]},
    3: {"trigonal_planar": [120.0] * 3, "trigonal_pyramidal": [109.47] * 3},
    4: {"tetrahedral": [109.47] * 6, "square_planar": [90.0] * 4 + [180.0] * 2},
    5: {"trigonal_bipyramidal": [90.0] * 6 + [120.0] * 3 + [180.0],
        "square_pyramidal": [90.0] * 8 + [180.0] * 2},
    6: {"octahedral": [90.0] * 12 + [180.0] * 3},
}


@dataclass(frozen=True)
class Site:
    index: int
    residue_index: int
    name: str
    element: str
    position: tuple[float, float, float]
    label: str
    serial: int
    formal_charge: int
    occupancy: float

    @property
    def metal(self) -> bool:
        return gemmi.Element(self.element).is_metal


@dataclass(frozen=True)
class Residue:
    identity: ResidueId
    chain_index: int
    chain_residue_index: int
    category: str
    modification: str | None
    parent: str | None
    peptide: bool
    sites: tuple[Site, ...]
    altlocs: tuple[str, ...]
    active_altloc: str | None
    atom_records: int


@dataclass(frozen=True)
class Connection:
    first: int
    second: int
    kind: str
    source: str
    confidence: str
    distance_angstrom: float
    order: float = 1.0
    peptide: bool = False
    isopeptide: tuple[int, int] | None = None


@dataclass
class Inventory:
    path: Path
    model_number: int
    model_count: int
    format: str
    residues: list[Residue]
    sites: dict[int, Site]
    connections: list[Connection]
    candidates: list[Connection]
    unresolved: list[dict]
    metals: dict[int, dict]
    library: ComponentLibrary

    def source(self, site: Site) -> dict:
        return {
            **asdict(self.residues[site.residue_index].identity),
            "model": self.model_number,
            "model_atom_index": site.index,
            "atom": site.name,
            "altloc": site.label or None,
            "serial": site.serial,
        }


def _active_sites(records: list[Site], label: str | None) -> tuple[tuple[Site, ...], tuple[str, ...], str | None]:
    alternates = tuple(sorted({site.label for site in records if site.label}))
    label = _choose_altloc(((site.name, site.label, site.occupancy) for site in records), label)
    selected = {}
    # A labeled copy is preferred over a shared copy of the same atom.
    for site in sorted(records, key=lambda a: (a.label != label, -a.occupancy, a.index)):
        if not site.label or site.label == label:
            selected.setdefault(site.name, site)
    return tuple(sorted(selected.values(), key=lambda a: a.index)), alternates, label


def _residue_data(structure_model: gemmi.Model, library: ComponentLibrary, altloc: str | None) -> list[Residue]:
    residues = []
    index = 0
    for chain_index, chain in enumerate(structure_model):
        for chain_residue_index, record in enumerate(chain):
            records = []
            for atom in record:
                index += 1
                coordinates = (atom.pos.x, atom.pos.y, atom.pos.z)
                if not all(isfinite(value) for value in coordinates):
                    raise ValueError(f"invalid coordinates for model atom {index}")
                records.append(Site(
                    index, len(residues), atom.name, atom.element.name, coordinates,
                    _altloc(atom.altloc), atom.serial, atom.charge,
                    atom.occ if isfinite(atom.occ) else 0.0,
                ))
            sites, labels, selected_altloc = _active_sites(records, altloc)
            identity = _identity(chain, record)
            component = library.lookup(identity.resname)
            category = _category(record)
            parent = (component.parent if component else None) or standard_parent(identity.resname)
            peptide = (category in ("protein", "modified_amino_acid") or bool(component and component.peptide)
                       or _has_peptide_backbone(sites))
            if peptide:
                category = "protein" if parent == identity.resname and category == "protein" else "modified_amino_acid"
            modification = None
            if category == "modified_amino_acid":
                if is_known_ptm(identity.resname):
                    modification = "known_ptm_component"
                elif parent and identity.resname in _PROTONATION_ALIASES:
                    category = "protein"
                    modification = "protonation_variant"
                else:
                    modification = "noncanonical_amino_acid"
            if len(sites) == 1 and sites[0].metal:
                category = "metal"
            residues.append(Residue(identity, chain_index, chain_residue_index, category, modification, parent,
                                    peptide, sites, labels, selected_altloc, len(records)))
    return residues


def _has_peptide_backbone(sites: tuple[Site, ...]) -> bool:
    atoms = {site.name: site for site in sites}
    if any(name not in atoms or atoms[name].element != element for name, element in _PEPTIDE_BACKBONE.items()):
        return False
    return all(low <= dist(atoms[one].position, atoms[two].position) <= high
               for one, two, low, high in (("N", "CA", 1.28, 1.61), ("CA", "C", 1.30, 1.67), ("C", "O", 1.13, 1.44)))


def _peptide_pair(first: Site, second: Site, residues: list[Residue], *, adjacent: bool) -> bool:
    if {first.name, second.name} != {"C", "N"} or {first.element, second.element} != {"C", "N"}:
        return False
    left, right = residues[first.residue_index], residues[second.residue_index]
    if not (left.peptide and right.peptide):
        return False
    if not adjacent:
        return left is not right
    if first.name != "C":
        left, right = right, left
    return left.chain_index == right.chain_index and right.chain_residue_index == left.chain_residue_index + 1


def _lysine_isopeptide_pair(first: Site, second: Site, residues: list[Residue]) -> tuple[int, int] | None:
    """Resolve the backbone acyl carbon and lysine epsilon nitrogen in role order."""
    carbon, nitrogen = (first, second) if first.element == "C" else (second, first)
    if (carbon.name, carbon.element, nitrogen.name, nitrogen.element) != ("C", "C", "NZ", "N"):
        return None
    if carbon.residue_index == nitrogen.residue_index:
        return None
    donor, acceptor = residues[carbon.residue_index], residues[nitrogen.residue_index]
    if not donor.peptide or not acceptor.peptide or acceptor.parent != "LYS":
        return None
    return carbon.index, nitrogen.index


def _make_connection(first: Site, second: Site, kind: str, source: str, confidence: str,
                     *, order: float = 1.0, peptide: bool = False) -> Connection:
    return Connection(min(first.index, second.index), max(first.index, second.index), kind, source, confidence,
                      dist(first.position, second.position), order, peptide)


def _address(address: gemmi.AtomAddress) -> tuple[ResidueId, str, str]:
    return (
        ResidueId(address.chain_name, str(address.res_id.seqid), address.res_id.name),
        address.atom_name, _altloc(address.altloc),
    )


def _annotated_links(structure: gemmi.Structure, model: gemmi.Model, residues: list[Residue],
                     sites: dict[int, Site]) -> tuple[dict, list, set]:
    selected_labels = {residue.identity: residue.active_altloc for residue in residues}
    by_address = defaultdict(list)
    by_serial = defaultdict(list)
    for atom in sites.values():
        by_address[(residues[atom.residue_index].identity, atom.name)].append(atom)
        by_serial[atom.serial].append(atom)
    all_serials = {atom.serial for chain in model for residue in chain for atom in residue}
    connections = {}
    unresolved = []
    inactive_pairs = set()

    for record in structure.connections:
        if record.type.name == "Hydrog":
            continue
        first_id, first_atom, first_alt = _address(record.partner1)
        second_id, second_atom, second_alt = _address(record.partner2)
        first_active = by_address[(first_id, first_atom)]
        second_active = by_address[(second_id, second_atom)]
        first_sites = [site for site in first_active if not first_alt or first_alt == site.label]
        second_sites = [site for site in second_active if not second_alt or second_alt == site.label]
        inactive = (
            first_alt and first_id in selected_labels and first_alt != selected_labels[first_id]
            or second_alt and second_id in selected_labels and second_alt != selected_labels[second_id]
        )
        if inactive:
            if record.asu.name != "Different" and len(first_active) == len(second_active) == 1:
                inactive_pairs.add(tuple(sorted((first_active[0].index, second_active[0].index))))
            continue
        category = connection_source(structure, record)
        source = f"PDB {category}" if structure.input_format == gemmi.CoorFormat.Pdb else f"mmCIF {category}"
        if record.asu.name == "Different" or len(first_sites) != 1 or len(second_sites) != 1:
            unresolved.append({
                "first": {**asdict(first_id), "atom": first_atom, "altloc": first_alt or None},
                "second": {**asdict(second_id), "atom": second_atom, "altloc": second_alt or None},
                "source": source,
                "reason": "crystal symmetry mate" if record.asu.name == "Different" else "missing or ambiguous active atom",
            })
            continue
        first, second = first_sites[0], second_sites[0]
        if first.index == second.index:
            continue
        kind = "coordination" if record.type.name == "MetalC" or first.metal or second.metal else "covalent"
        link = _make_connection(first, second, kind, source, "annotated",
                                peptide=kind == "covalent" and _peptide_pair(first, second, residues, adjacent=False))
        connections[(link.first, link.second)] = link

    for first_serial, peers in structure.conect_map.items():
        for second_serial, count in Counter(peers).items():
            first_sites, second_sites = by_serial[first_serial], by_serial[second_serial]
            if len(first_sites) != 1 or len(second_sites) != 1:
                if (not first_sites and first_serial in all_serials) or (not second_sites and second_serial in all_serials):
                    continue
                if first_sites or second_sites:
                    unresolved.append({"serials": [first_serial, second_serial], "source": "PDB CONECT",
                                       "reason": "missing or ambiguous active atom"})
                continue
            first, second = first_sites[0], second_sites[0]
            if first.index == second.index:
                continue
            kind = "coordination" if first.metal or second.metal else "covalent"
            link = _make_connection(first, second, kind, "PDB CONECT", "annotated",
                                    order=1.0 if kind == "coordination" else float(min(3, count)),
                                    peptide=kind == "covalent" and _peptide_pair(first, second, residues, adjacent=False))
            key = (link.first, link.second)
            existing = connections.get(key)
            if existing is None or (existing.source == "PDB CONECT" and link.order > existing.order):
                connections[key] = link
    return connections, unresolved, inactive_pairs


def _override_pair(value: list, sites: dict[int, Site]) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2 or any(type(index) is not int or index not in sites for index in value):
        raise ValueError("connection overrides require two active one-based model atom indices")
    first, second = sorted(value)
    if first == second:
        raise ValueError("a connection requires distinct model atoms")
    return first, second


def _connection_overrides(connections: dict, sites: dict[int, Site], residues: list[Residue], overrides: dict) -> set:
    ignores = {_override_pair(pair, sites) for pair in overrides.get("ignore_links", [])}
    for key in ignores:
        connections.pop(key, None)
    for entry in overrides.get("links", []):
        first_index, second_index = _override_pair(entry.get("atoms"), sites)
        first, second = sites[first_index], sites[second_index]
        kind = entry.get("kind", "covalent")
        if kind not in {"covalent", "coordination"}:
            raise ValueError("connection override kind must be covalent or coordination")
        order = entry.get("order", 1)
        if type(order) not in (float, int) or order not in (1, 1.5, 2, 3, 4):
            raise ValueError("connection override order must be 1, 1.5, 2, 3 or 4")
        link = _make_connection(first, second, kind, "user override", "user", order=order,
                                peptide=kind == "covalent" and _peptide_pair(first, second, residues, adjacent=False))
        connections[(first_index, second_index)] = link
    return ignores


def _coordination_contact(first: Site, second: Site, residues: list[Residue], distance: float) -> bool:
    metal, donor = (first, second) if first.metal else (second, first)
    if donor.element not in _DONORS or distance < 1.35:
        return False
    if donor.name == "N" and residues[donor.residue_index].peptide:
        return False
    limits = _COORDINATION_LIMITS.get(metal.element)
    return limits is not None and distance <= limits[donor.element in {"S", "Se", "Cl", "Br", "I"}]


def _infer_links(residues: list[Residue], sites: dict[int, Site], connections: dict, ignored: set) -> list[Connection]:
    heavy = [site for site in sites.values() if site.element not in {"H", "D", "X"}]
    if len(heavy) < 2:
        return []
    tree = cKDTree([site.position for site in heavy])
    plausible = []
    unresolved = []
    for left_index, right_index in sorted(tree.query_pairs(3.5)):
        first, second = heavy[left_index], heavy[right_index]
        key = (min(first.index, second.index), max(first.index, second.index))
        if key in connections or key in ignored:
            continue
        distance = dist(first.position, second.position)
        if first.metal or second.metal:
            if _coordination_contact(first, second, residues, distance):
                connections[key] = _make_connection(first, second, "coordination", "metal/donor distance screen", "inferred")
            continue
        if first.residue_index == second.residue_index:
            continue
        if 1.18 <= distance <= 1.58 and _peptide_pair(first, second, residues, adjacent=True):
            connections[key] = _make_connection(first, second, "covalent", "adjacent peptide geometry", "inferred", peptide=True)
            continue
        if first.name == second.name == "SG" and first.element == second.element == "S" and 1.83 <= distance <= 2.25:
            connections[key] = _make_connection(first, second, "covalent", "disulfide distance screen", "inferred")
            continue
        left, right = residues[first.residue_index], residues[second.residue_index]
        if "water" in {left.category, right.category} or not {first.element, second.element} <= _CROSS_LINK_ELEMENTS:
            continue
        if first.name in {"C", "CA", "O", "N"} and second.name in {"C", "CA", "O", "N"} and left.peptide and right.peptide:
            continue
        radii = _PERIODIC.GetRcovalent(first.element) + _PERIODIC.GetRcovalent(second.element)
        if radii - 0.18 <= distance <= radii + 0.10:
            contact = _make_connection(first, second, "covalent", "cross-residue covalent distance screen", "low")
            isopeptide = _lysine_isopeptide_pair(first, second, residues)
            if isopeptide is None:
                plausible.append(contact)
            else:
                unresolved.append(replace(contact, isopeptide=isopeptide))
    frequency = Counter(atom for link in plausible for atom in (link.first, link.second))
    linked = {
        atom for link in connections.values()
        if link.kind == "covalent" and not link.peptide and sites[link.first].residue_index != sites[link.second].residue_index
        for atom in (link.first, link.second)
    }
    for link in plausible:
        if frequency[link.first] == frequency[link.second] == 1 and not {link.first, link.second} & linked:
            connections[(link.first, link.second)] = link
        else:
            unresolved.append(link)
    return unresolved


def _geometry(site: Site, donors: list[Site]) -> tuple[str, float | None]:
    if len(donors) <= 1:
        return ("isolated" if not donors else "one_donor", None)
    ideal = _ANGLE_REFERENCES.get(len(donors))
    if ideal is None:
        return "unassigned", None
    directions = np.asarray([donor.position for donor in donors]) - site.position
    lengths = np.linalg.norm(directions, axis=1)
    if np.min(lengths) < 1e-6:
        return "unassigned", None
    unit = directions / lengths[:, None]
    angles = sorted(float(np.degrees(np.arccos(np.clip(np.dot(unit[i], unit[j]), -1.0, 1.0))))
                    for i, j in combinations(range(len(donors)), 2))
    best_geometry, rms = min(
        ((name, float(np.sqrt(np.mean((np.asarray(angles) - reference) ** 2))))
         for name, reference in ideal.items()), key=lambda item: item[1],
    )
    return ("distorted" if rms > 24.0 else best_geometry, round(rms, 3))


def _estimate_metal(site: Site, donors: list[Site], residue: Residue, library: ComponentLibrary,
                    override: int | None) -> dict:
    geometry, rms = _geometry(site, donors)
    states = _TRANSITION_STATES.get(site.element, {})
    prior = _IONS.get(site.element)
    if prior is not None:
        states = {prior: (1,)}
    component = library.lookup(residue.identity.resname)
    template_atom = component.atoms.get(site.name) if component else None
    formal_charge = site.formal_charge or (template_atom.formal_charge if template_atom else 0)
    if override is not None:
        oxidation, source = override, "user oxidation-state override"
    elif formal_charge:
        oxidation, source = formal_charge, "deposited atom or CCD charge"
    elif site.element == "Cu":
        oxidation = 1 if geometry == "linear" else 2
        source = "provisional copper geometry prior"
    else:
        oxidation = next(iter(states), None)
        source = "common ion" if prior is not None else "provisional oxidation-state prior"
    spin_candidates = states.get(oxidation, ())
    if oxidation == 2 and site.element == "Ni" and geometry == "square_planar":
        spin_candidates = (1, 3)
    return {
        "model_atom_index": site.index, "element": site.element,
        "oxidation_state": oxidation, "oxidation_source": source,
        "oxidation_candidates": list(states), "multiplicity_candidates": list(spin_candidates),
        "recommended_multiplicity": next(iter(spin_candidates), None),
        "geometry": geometry, "geometry_rms_degrees": rms,
        "donors": [{"model_atom_index": donor.index, "distance_angstrom": dist(site.position, donor.position)}
                   for donor in donors],
        "confidence": "user" if override is not None else "moderate" if prior is not None or formal_charge else "low",
    }


def _index_overrides(overrides: dict, key: str, sites: dict[int, Site]) -> dict[int, int]:
    parsed = {}
    for index, value in overrides.get(key, {}).items():
        try:
            index = int(index)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{key} requires one-based model atom indices") from exc
        if index not in sites or type(value) is not int:
            raise ValueError(f"{key} requires a known one-based model atom index and an integer value")
        parsed[index] = value
    return parsed


def _inventory(path: Path, model_number: int, altloc: str | None, ccd_path: Path | None, overrides: dict) -> Inventory:
    path = Path(path)
    structure, model = _read_model(path, model_number)
    library = ComponentLibrary(path, ccd_path)
    residues = _residue_data(model, library, altloc)
    sites = {atom.index: atom for residue in residues for atom in residue.sites}
    if not sites:
        raise ValueError("the selected structure model contains no atoms")
    connections, unresolved, inactive_pairs = _annotated_links(structure, model, residues, sites)
    ignored = _connection_overrides(connections, sites, residues, overrides)
    for key, link in connections.items():
        if link.kind != "covalent" or link.peptide or link.order != 1.0:
            continue
        isopeptide = _lysine_isopeptide_pair(sites[link.first], sites[link.second], residues)
        if isopeptide is not None:
            connections[key] = replace(link, isopeptide=isopeptide)
    candidates = _infer_links(residues, sites, connections, ignored | inactive_pairs)
    donors: dict[int, list[Site]] = defaultdict(list)
    for link in connections.values():
        if link.kind != "coordination":
            continue
        first, second = sites[link.first], sites[link.second]
        if first.metal:
            donors[first.index].append(second)
        if second.metal:
            donors[second.index].append(first)
    oxidation = _index_overrides(overrides, "oxidation_states", sites)
    if any(not sites[index].metal for index in oxidation):
        raise ValueError("oxidation_states may only address metal atoms")
    for index, value in _index_overrides(overrides, "formal_charges", sites).items():
        if sites[index].metal and oxidation.setdefault(index, value) != value:
            raise ValueError(f"conflicting formal charge and oxidation state for metal atom {index}")
    metals = {
        site.index: _estimate_metal(site, sorted(donors[site.index], key=lambda donor: donor.index),
                                   residues[site.residue_index], library, oxidation.get(site.index))
        for site in sites.values() if site.metal
    }
    return Inventory(path, model_number, len(structure), structure.input_format.name, residues, sites,
                     [connections[key] for key in sorted(connections)], candidates, unresolved, metals, library)


def analyze_structure(path: Path, model_number: int = 1, *, altloc: str | None = None,
                      ccd_path: Path | None = None, overrides: dict | None = None) -> dict:
    """Inspect source atom identities and the evidence for inferred links and electronic states."""
    from .chromophore import find_chromophores

    inventory = _inventory(path, model_number, altloc, ccd_path, overrides or {})

    def record(link: Connection) -> dict:
        result = {
            "atoms": [inventory.source(inventory.sites[index]) for index in (link.first, link.second)],
            "kind": link.kind, "order": link.order, "peptide": link.peptide,
            "source": link.source, "confidence": link.confidence, "distance_angstrom": link.distance_angstrom,
        }
        if link.isopeptide is not None:
            carbon, nitrogen = link.isopeptide
            result.update(subtype="isopeptide", isopeptide={
                "acyl": inventory.source(inventory.sites[carbon]),
                "amine": inventory.source(inventory.sites[nitrogen]),
            })
        return result

    involved = {
        inventory.sites[index].residue_index
        for link in inventory.connections if not link.peptide
        if inventory.sites[link.first].residue_index != inventory.sites[link.second].residue_index
        for index in (link.first, link.second)
    }
    report = {
        "schema_version": 1, "source": str(inventory.path.resolve()), "format": inventory.format,
        "model": inventory.model_number, "model_count": inventory.model_count,
        "residue_counts": dict(Counter(residue.category for residue in inventory.residues)),
        "residues": [{
            **asdict(residue.identity), "category": residue.category, "modification": residue.modification,
            "parent": residue.parent, "atom_records": residue.atom_records, "altlocs": list(residue.altlocs),
            "active_altloc": residue.active_altloc, "atom_indices": [site.index for site in residue.sites],
        } for residue in inventory.residues],
        "connections": [record(link) for link in inventory.connections],
        "candidate_connections": [record(link) for link in inventory.candidates],
        "unresolved_connections": inventory.unresolved,
        "targets": [{**asdict(residue.identity), "category": residue.category}
                    for index, residue in enumerate(inventory.residues)
                    if index in involved or residue.category in {"modified_amino_acid", "ligand", "metal"}],
        "metals": [{**metal, "source": inventory.source(inventory.sites[index])}
                   for index, metal in inventory.metals.items()],
    }
    report["chromophores"] = find_chromophores(report)
    return report
