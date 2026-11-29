"""Whole-system assembly and explicit, multi-engine topology exchange."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, replace
from hashlib import sha256
from io import StringIO
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence
import json
from xml.etree import ElementTree as ET

import numpy as np
import openmm as mm
import parmed
from openmm import app, unit
from scipy.optimize import linear_sum_assignment

from ._glycan_graph import is_sugar
from ._glycosylation import assemble_glycosylated, glycan_links
from ._gromacs_pairs import use_native_14_parameters, with_explicit_14_charges
from ._metal_topology import apply_metal_models, is_metal
from ._topology_openmm import (
    KCAL_TO_KJ,
    NM,
    exception_parameters,
    nonbonded_force,
    pair,
    parmed_structure,
    particle_parameters,
    patch_system,
    read_charmm_lj,
)
from ._nucleic_topology import (
    register_charmm_nucleic_templates,
    relax_added_nucleic_hydrogens,
    split_nucleic_chain_records,
)
from ._sulfated_glycans import SULFATED_SUGARS
from .cluster_identity import bound_atom_count
from .storage import artifact_digests
from .structures import _altloc, _choose_altloc, _links, _read_model, _same_atom_identity


ANGSTROM = unit.angstrom
WATER = {"HOH", "WAT", "SOL", "TIP3", "TIP3P"}
_FAMILIES = {
    "amber19sb": ("amber19-all.xml", "amber19/opc.xml", "OPC", "tip4pew", 1 / 1.2, 0.5),
    "charmm36m": ("charmm36_2024.xml", "charmm36_2024/water.xml", "CHARMM-modified TIP3P", "tip3p", 1.0, 1.0),
}


def normalize_forcefield(forcefield: str) -> str:
    name = forcefield.lower()
    if name == "ff19sb":
        name = "amber19sb"
    if name not in _FAMILIES:
        raise ValueError("forcefield must be ff19sb or charmm36m")
    return name


@dataclass
class TopologyIR:
    """Indexed topology, canonical ParmEd parameters, and exact OpenMM simulation forces."""

    topology: app.Topology
    system: mm.System
    positions: unit.Quantity
    structure: parmed.Structure
    forcefield: str
    reference_types: list[str]
    template_names: list[str]
    source_atoms: dict[int, dict]
    cluster_atoms: dict[int, int]
    coordination_pairs: list[tuple[int, int]]
    provenance: dict
    diagnostics: list[dict]
    native_amber: parmed.amber.AmberParm | None = None

    @property
    def positions_angstrom(self) -> np.ndarray:
        return np.asarray(self.positions.value_in_unit(ANGSTROM))

    @property
    def charge_e(self) -> float:
        return sum(charge for charge, _, _ in particle_parameters(self.system))

    def to_dict(self) -> dict:
        """Expose canonical chemistry and exact exclusions with explicit physical units."""
        return _serialize_ir(self)

def _class_urey_parameters(row):
    if set(row.attrib) != {"class1", "class2", "class3", "d", "k"}:
        return None
    classes = tuple(row.attrib[f"class{i}"] for i in (1, 2, 3))
    if not all(classes):
        return None
    return min(classes, classes[::-1]), (float(row.attrib["d"]), float(row.attrib["k"]))


def _load_forcefield(xml, water_file, template_files, family):
    names = [str(Path(path)) for path in template_files]
    if family != "charmm36m" or not names:
        return app.ForceField(xml, water_file, *names), []

    def source_file(name):
        path = Path(name)
        return path if path.is_file() else Path(app.__file__).parent / "data" / path

    native = [source_file(name) for name in (xml, water_file)]
    if not all(path.is_file() for path in native):
        return app.ForceField(xml, water_file, *names), []
    parent_terms = defaultdict(set)
    for path in native:
        for row in ET.parse(path).findall("./AmoebaUreyBradleyForce/UreyBradley"):
            if (entry := _class_urey_parameters(row)) is not None:
                key, values = entry
                parent_terms[key].add(values)

    diagnostics = []
    inputs = []
    for name in names:
        path = source_file(name)
        if not path.is_file():
            inputs.append(name)
            continue
        doc = ET.parse(path)
        removed = 0
        for generator in doc.findall("./AmoebaUreyBradleyForce"):
            grouped = defaultdict(list)
            for row in generator.findall("UreyBradley"):
                if (entry := _class_urey_parameters(row)) is not None:
                    key, values = entry
                    grouped[key].append((row, values))
            for key, rows in grouped.items():
                values = {parameters for _, parameters in rows}
                if len(values) == 1 and values == parent_terms.get(key):
                    for row, _ in rows:
                        generator.remove(row)
                    removed += len(rows)
        if not removed:
            inputs.append(name)
            continue
        # OpenMM resolves relative includes against the filename for on-disk inputs.
        for include in doc.findall("./Include"):
            included = path.parent / include.attrib["file"]
            if included.is_file():
                include.set("file", str(included.resolve()))
        inputs.append(StringIO(ET.tostring(doc.getroot(), encoding="unicode")))
        diagnostics.append({
            "level": "info", "code": "redundant_parent_urey_bradley_parameters",
            "template_file": str(path.resolve()), "removed_rows": removed,
        })
    return app.ForceField(*(str(path) for path in native), *inputs), diagnostics


def _bond_indices(topology: app.Topology) -> set[tuple[int, int]]:
    return {pair(first.index, second.index) for first, second in topology.bonds()}


def _label(chain: str, residue: str, resname: str, name: str) -> tuple[str, str, str, str]:
    return chain, residue, resname, name


def _insert_hydrogens(topology, positions, pending):
    """Rebuild contiguous residues and return the observed and synthetic atom maps."""
    rebuilt = app.Topology()
    out_positions = []
    mapped, synthetic = {}, {}
    for chain in topology.chains():
        target_chain = rebuilt.addChain(chain.id)
        for residue in chain.residues():
            target_residue = rebuilt.addResidue(residue.name, target_chain, residue.id, residue.insertionCode)
            for atom in residue.atoms():
                mapped[atom.index] = rebuilt.addAtom(atom.name, atom.element, target_residue, atom.id)
                out_positions.append(positions[atom.index])
            for index, name, xyz, parent in pending.get(residue.index, []):
                site = rebuilt.addAtom(name, app.element.hydrogen, target_residue, f"cluster:{index}")
                synthetic[index] = site
                out_positions.append(mm.Vec3(*xyz))
                rebuilt.addBond(mapped[parent], site)
    for bond in topology.bonds():
        rebuilt.addBond(mapped[bond.atom1.index], mapped[bond.atom2.index], type=bond.type, order=bond.order)
    return rebuilt, out_positions, mapped, synthetic


def _read_topology(source: Path, model_number: int, cluster: dict | None, *,
                   residue_names: Mapping[str, str] | None = None, altloc: str | None = None):
    structure, model = _read_model(source, model_number)
    aliases = residue_names or {}
    topology = app.Topology()
    positions = []
    source_records = {}
    by_source_index = {}
    by_identity: dict[tuple[str, str, str, str], list] = {}
    by_serial: dict[int, list] = {}
    altlocs, selected_alternates = {}, {}
    if cluster:
        altloc = cluster.get("altloc", altloc)
        for atom in cluster["atoms"]:
            identity = atom.get("source")
            if not identity or not identity.get("altloc"):
                continue
            key = (identity["chain"], identity["residue"], identity["resname"])
            previous = altlocs.setdefault(key, identity["altloc"])
            if identity["altloc"] != previous:
                raise ValueError(f"cluster selects multiple conformers for residue {key}")

    source_index = 0
    for chain in model:
        out_chain = topology.addChain(chain.name)
        for residue in chain:
            residue_name = "HOH" if residue.name in WATER else aliases.get(residue.name, residue.name)
            residue_id = str(residue.seqid)
            insertion = _altloc(residue.seqid.icode)
            numerical_id = residue_id[:-len(insertion)] if insertion else residue_id
            out_residue = topology.addResidue(residue_name, out_chain, numerical_id, insertion)
            residue_key = (chain.name, residue_id, residue.name)
            required = altlocs.get(residue_key)
            chosen = _choose_altloc(((atom.name, _altloc(atom.altloc), atom.occ) for atom in residue),
                                    required or altloc)
            if required is not None and chosen != required:
                raise ValueError(f"alternate location {required!r} missing at {chain.name}:{residue_id}")
            selected_alternates[residue_key] = chosen
            labeled_names = {atom.name for atom in residue if chosen and _altloc(atom.altloc) == chosen}
            existing_names: set[str] = set()
            for atom in residue:
                source_index += 1
                alt = _altloc(atom.altloc)
                if (alt and alt != chosen) or (not alt and atom.name in labeled_names):
                    continue
                if atom.name in existing_names:
                    raise ValueError(f"ambiguous atom {atom.name!r} at {chain.name}:{residue_id}")
                existing_names.add(atom.name)
                element = app.Element.getByAtomicNumber(atom.element.atomic_number) if atom.element.atomic_number > 0 else None
                atom_id = f"source:{source_index}"
                result = topology.addAtom(atom.name, element, out_residue, atom_id)
                xyz = (atom.pos.x, atom.pos.y, atom.pos.z)
                if not np.isfinite(xyz).all():
                    raise ValueError(f"nonfinite coordinates at {chain.name}:{residue_id}:{atom.name}")
                positions.append(mm.Vec3(*xyz))
                record = dict(
                    chain=chain.name, residue=residue_id, resname=residue.name, atom=atom.name,
                    model=model_number, model_atom_index=source_index, altloc=alt or None, serial=atom.serial,
                )
                source_records[atom_id] = record
                by_source_index[source_index] = result
                by_identity.setdefault(_label(chain.name, residue_id, residue.name, atom.name), []).append(result)
                by_serial.setdefault(atom.serial, []).append(result)
    if not positions:
        raise ValueError("the selected structural model has no atoms")

    for atom in topology.atoms():
        if atom.residue.name == "HOH" and atom.element is None and atom.name not in ("M", "EP", "EPW"):
            raise ValueError(f"unrecognized water virtual particle {atom.name}")
    topology.createStandardBonds()
    existing = _bond_indices(topology)
    coordination = set()
    explicit_covalent = set()

    def add_link(first, second, *, coordination_only=False, covalent=False, order=None):
        key = pair(first.index, second.index)
        if key[0] == key[1]:
            return
        if is_metal(first) or is_metal(second):
            coordination.add(key)
            if covalent:
                explicit_covalent.add(key)
            return
        if coordination_only:
            raise ValueError("a coordination edge must include a metal atom")
        if key not in existing:
            topology.addBond(first, second, order=order)
            existing.add(key)

    for first_serial, neighbors in structure.conect_map.items():
        firsts = by_serial.get(first_serial, [])
        if len(firsts) != 1:
            continue
        first = firsts[0]
        for other_serial in neighbors:
            seconds = by_serial.get(other_serial, [])
            if len(seconds) != 1:
                continue
            second = seconds[0]
            if first.element is None or second.element is None:
                continue
            add_link(first, second)
    annotated_disulfide_sites = set()
    for link in _links(structure, model):
        if link.kind not in {"Covale", "Disulf", "MetalC"} or link.symmetry == "Different" or not link.first or not link.second:
            continue
        first = _label(link.first.chain, link.first.residue, link.first.resname, link.first_atom)
        second = _label(link.second.chain, link.second.residue, link.second.resname, link.second_atom)
        firsts, seconds = by_identity.get(first, []), by_identity.get(second, [])
        if first[-1] == second[-1] == "SG" and (link.first_altloc or link.second_altloc):
            # A conformer-specific annotation takes precedence over proximity inference.
            annotated_disulfide_sites.update(firsts + seconds)
        if any(label and key[:3] in selected_alternates and label != selected_alternates[key[:3]]
               for key, label in ((first, link.first_altloc), (second, link.second_altloc))):
            continue
        firsts = [atom for atom in firsts if not link.first_altloc or source_records[atom.id]["altloc"] == link.first_altloc]
        seconds = [atom for atom in seconds if not link.second_altloc or source_records[atom.id]["altloc"] == link.second_altloc]
        if len(firsts) == len(seconds) == 1:
            if first[-1] == second[-1] == "SG":
                annotated_disulfide_sites.update(firsts + seconds)
            add_link(firsts[0], seconds[0], coordination_only=link.kind == "MetalC", covalent=link.kind == "Covale")
        elif link.kind == "Covale" and (is_sugar(link.first.resname) or is_sugar(link.second.resname)):
            if first[:3] in selected_alternates and second[:3] in selected_alternates:
                raise ValueError(f"missing or ambiguous source atom in deposited glycan connection {link}")

    if annotated_disulfide_sites:
        projection = app.Modeller(topology, positions * ANGSTROM)
        projection.delete(annotated_disulfide_sites)
        projection.topology.createDisulfideBonds(projection.positions)
        original = {atom.id: atom for atom in topology.atoms()}
        for first, second in projection.topology.bonds():
            if first.name == second.name == "SG":
                add_link(original[first.id], original[second.id])
    else:
        topology.createDisulfideBonds(positions * ANGSTROM)
        existing = _bond_indices(topology)

    cluster_ids: dict[int, str] = {}
    if cluster:
        _validate_cluster(cluster)
        local = {}
        for index, atom in enumerate(cluster["atoms"]):
            reference = atom.get("source")
            if atom.get("role") == "cap" or not reference:
                continue
            source_atom = by_source_index.get(reference.get("model_atom_index"))
            if source_atom is None and "model_atom_index" not in reference:
                identity = _label(reference["chain"], reference["residue"], reference["resname"], reference["atom"])
                candidates = by_identity.get(identity, [])
                source_atom = candidates[0] if len(candidates) == 1 else None
            if source_atom is None or not _same_atom_identity(source_records[source_atom.id], reference):
                raise ValueError(f"could not resolve cluster source atom {index} uniquely")
            if source_atom.element is None or source_atom.element.symbol != atom["element"]:
                raise ValueError(f"element mismatch at cluster source atom {index}")
            local[index] = source_atom

        pending: dict[int, list] = {}
        for index, atom in enumerate(cluster["atoms"]):
            if index in local or atom.get("role") == "cap":
                continue
            parent = local.get(atom.get("parent_qm_index"))
            if atom["element"] != "H" or parent is None:
                continue
            name = str(atom["name"])
            matches = [candidate for candidate in parent.residue.atoms() if candidate.name == name]
            if matches:
                result = matches[0]
                if result.element != app.element.hydrogen or pair(result.index, parent.index) not in existing:
                    raise ValueError(f"generated hydrogen {index} conflicts with source residue atom {name}")
            else:
                xyz = tuple(atom["position_angstrom"])
                if len(xyz) != 3 or not np.isfinite(xyz).all():
                    raise ValueError(f"invalid coordinates for generated hydrogen {index}")
                pending.setdefault(parent.residue.index, []).append((index, name, xyz, parent.index))
                continue
            local[index] = result

        if pending:
            topology, positions, mapped, synthetic = _insert_hydrogens(topology, positions, pending)
            local = {index: mapped[atom.index] for index, atom in local.items()}
            local.update(synthetic)
            coordination = {pair(mapped[first].index, mapped[second].index) for first, second in coordination}
            explicit_covalent = {pair(mapped[first].index, mapped[second].index) for first, second in explicit_covalent}
            existing = _bond_indices(topology)

        for entry in cluster.get("bonds", []):
            first, second = entry["atoms"]
            if first not in local or second not in local:
                continue
            order = entry.get("order")
            add_link(
                local[first], local[second], order=order,
                coordination_only=entry.get("kind") == "coordination", covalent=entry.get("kind") == "covalent",
            )
        cluster_ids = {index: atom.id for index, atom in local.items()}
        if len(set(cluster_ids.values())) != len(cluster_ids):
            raise ValueError("cluster atom mapping must be one-to-one")

    if structure.cell.is_crystal():
        cell = structure.cell
        vectors = parmed.geometry.box_lengths_and_angles_to_vectors(cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma)
        topology.setPeriodicBoxVectors(vectors)
    return topology, positions * ANGSTROM, source_records, cluster_ids, coordination, explicit_covalent


def _validate_cluster(cluster):
    if cluster.get("schema_version") != 1 or not isinstance(cluster.get("atoms"), list) or not cluster["atoms"]:
        raise ValueError("unsupported or empty cluster document")
    count = len(cluster["atoms"])
    for bond in cluster.get("bonds", []):
        _indices(bond["atoms"], count, 2)


def _indices(indices, size: int, length: int):
    if len(indices) != length or any(type(i) is not int or not 0 <= i < size for i in indices) or len(set(indices)) != length:
        raise ValueError(f"expected {length} distinct zero-based indices in [0, {size})")


def _validate_patch(parameters: dict, cluster: dict, forcefield: str) -> tuple[list[tuple[str, list[int]]], int]:
    if parameters.get("schema_version") != 1 or normalize_forcefield(parameters["forcefield"]) != forcefield:
        raise ValueError("fitted parameters use a different force-field family or schema")
    if "water_model" in parameters:
        water = str(parameters["water_model"]).lower().replace(" ", "-").replace("_", "-")
        allowed = {"opc"} if forcefield == "amber19sb" else {"charmm-tip3p", "charmm-modified-tip3p"}
        if water not in allowed:
            raise ValueError("fitted parameters were calibrated against a different water model")
    terms = []
    count = bound_atom_count(cluster, parameters)
    for name, length in (("bonds", 2), ("angles", 3), ("torsions", 4), ("charges", 1), ("nonbonded", 1), ("cmaps", 5)):
        seen = set()
        for term in parameters.get(name, []):
            if length == 1:
                indices = [term["atom"]]
            elif name == "cmaps":
                first, second = term["torsions"]
                if len(first) != 4 or len(second) != 4 or list(first[1:]) != list(second[:-1]):
                    raise ValueError("a fitted CMAP needs two torsions on an ordered five-atom path")
                indices = [*first, second[-1]]
            else:
                indices = term["atoms"]
            _indices(indices, count, length)
            key = min(tuple(indices), tuple(indices[::-1]))
            if key in seen:
                raise ValueError(f"duplicate fitted {name} entry at cluster indices {indices}")
            seen.add(key)
            terms.append((name, list(indices)))
    return terms, count


def _patch_mapping_diagnostics(terms, cluster, mapping) -> list[dict]:
    diagnostics = []
    for name, indices in terms:
        unmapped = [index for index in indices if index not in mapping]
        if any(cluster["atoms"][index].get("role") != "cap" for index in unmapped):
            raise ValueError(f"fitted {name} entry refers to unmapped non-cap atoms {unmapped}")
        if unmapped:
            diagnostics.append({"level": "info", "code": "cap_term_not_transferred", "kind": name, "cluster_atoms": indices})
    return diagnostics


def _verify_nbfix(system, parameters, mapping, reference_types):
    """Check declared CGenFF pairs against the loaded native ordinary and 1–4 tables."""
    if not parameters or not parameters.get("nbfix"):
        return []
    lj = read_charmm_lj(system)
    if lj is None:
        raise ValueError("NBFIX reference pairs require a typed CHARMM Lennard-Jones force")
    names = [name.upper() for name in reference_types]
    for term in parameters.get("nonbonded", []):
        if term["atom"] in mapping and term.get("type"):
            names[mapping[term["atom"]]] = term["type"].upper()
    by_name: dict[str, set[int]] = {}
    for index, name in enumerate(names):
        by_name.setdefault(name, set()).add(lj.types[index])
    pairs14_by_name: dict[tuple[str, str], list] = {}
    for (first, second), values in lj.pairs14.items():
        pairs14_by_name.setdefault(tuple(sorted((names[first], names[second]))), []).append(values)

    diagnostics = []
    for term in parameters["nbfix"]:
        first, second = sorted(name.upper() for name in term["types"])
        if first not in by_name or second not in by_name:
            diagnostics.append({"level": "info", "code": "nbfix_type_not_in_system", "types": [first, second]})
            continue
        sigma12 = float(term["sigma_angstrom"]) / 10
        epsilon12 = float(term["epsilon_kcal_mol"]) * KCAL_TO_KJ
        sigma14 = float(term.get("sigma_14_angstrom", term["sigma_angstrom"])) / 10
        epsilon14 = float(term.get("epsilon_14_kcal_mol", term["epsilon_kcal_mol"])) * KCAL_TO_KJ
        ordinary = [lj.pair_parameters(i, j) for i in by_name[first] for j in by_name[second]]
        measured14 = pairs14_by_name.get((first, second), [])
        for measured, expected, kind in (
            (ordinary, (sigma12, epsilon12), "LJ"), (measured14, (sigma14, epsilon14), "LJ14"),
        ):
            for sigma, epsilon in measured:
                if not np.isclose(epsilon, expected[1], rtol=1e-7, atol=1e-9) or (
                    expected[1] and not np.isclose(sigma, expected[0], rtol=1e-7, atol=1e-9)
                ):
                    raise ValueError(f"{kind} NBFIX for {first}/{second} differs from the loaded native template")
        if not measured14:
            diagnostics.append({"level": "info", "code": "nbfix14_pair_not_present", "types": [first, second]})
    return diagnostics


def _atom_key(atom):
    return atom.residue.index, atom.name, atom.element.atomic_number if atom.element is not None else 0


def _remove_closed_peptide_terminal_hydrogens(modeller: app.Modeller, origin: dict[tuple, str]) -> int:
    """Remove only hydrogens added for an open N terminus at an observed peptide closure."""
    ends = set()
    for chain in modeller.topology.chains():
        residues = [
            residue for residue in chain.residues()
            if {"N", "CA", "C", "O"} <= {atom.name for atom in residue.atoms()}
        ]
        if len(residues) >= 2:
            ends.add((residues[0], residues[-1]))
    if not ends:
        return 0

    bonds = list(modeller.topology.bonds())
    closed_nitrogens = set()
    for first, second in bonds:
        if first.name == "C" and second.name == "N":
            first, second = second, first
        if first.name == "N" and second.name == "C" and (first.residue, second.residue) in ends:
            closed_nitrogens.add(first)
    removed = []
    for first, second in bonds:
        if second in closed_nitrogens:
            first, second = second, first
        if (
            first in closed_nitrogens
            and second.residue == first.residue
            and second.name in {"H2", "H3"}
            and second.element == app.element.hydrogen
            and _atom_key(second) not in origin
        ):
            removed.append(second)
    if removed:
        modeller.delete(removed)
    return len(removed)


def _atom_lookup(topology: app.Topology, origin: dict[tuple, str]) -> dict[str, int]:
    atoms: dict[str, int] = {}
    for atom in topology.atoms():
        identifier = origin.get(_atom_key(atom))
        if identifier is not None:
            if identifier in atoms:
                raise ValueError("source identities became ambiguous during system assembly")
            atoms[identifier] = atom.index
    return atoms


def _remap_generated_hydrogens(modeller, cluster, cluster_ids, origin):
    """Associate replaced native hydrogen names using their bonded heavy parent and geometry."""
    if not cluster:
        return []
    final = _atom_lookup(modeller.topology, origin)
    available = defaultdict(list)
    mapped_indices = set(final.values())
    for first, second in modeller.topology.bonds():
        if second.element == app.element.hydrogen:
            first, second = second, first
        if first.element == app.element.hydrogen and first.index not in mapped_indices:
            available[second.index].append(first)

    pending = defaultdict(list)
    for index, identifier in cluster_ids.items():
        if not identifier.startswith("cluster:") or identifier in final:
            continue
        atom = cluster["atoms"][index]
        parent_id = cluster_ids.get(atom.get("parent_qm_index"))
        if parent_id in final:
            pending[final[parent_id]].append((index, identifier))
    positions = list(modeller.positions.value_in_unit(ANGSTROM))
    old_keys = {identifier: key for key, identifier in origin.items()}
    report = []
    for parent, hydrogens in pending.items():
        candidates = sorted(available[parent], key=lambda atom: atom.index)
        if not candidates:
            continue
        source = np.asarray([cluster["atoms"][index]["position_angstrom"] for index, _ in hydrogens])
        target = np.asarray([positions[atom.index] for atom in candidates])
        costs = np.linalg.norm(source[:, None, :] - target[None, :, :], axis=-1)
        rows, columns = linear_sum_assignment(costs)
        for row, column in zip(rows, columns, strict=True):
            index, identifier = hydrogens[row]
            atom = candidates[column]
            if identifier in old_keys:
                del origin[old_keys[identifier]]
            origin[_atom_key(atom)] = identifier
            positions[atom.index] = mm.Vec3(*source[row])
            report.append({"qm_index": index, "qm_name": cluster["atoms"][index]["name"], "native_name": atom.name,
                           "assignment_distance_angstrom": float(costs[row, column])})
    if report:
        modeller.positions = positions * ANGSTROM
    return report


def _cluster_microstate_constraints(cluster, topology, cluster_indices):
    bound = {}
    if not cluster:
        return bound
    residues = {atom.index: atom.residue for atom in topology.atoms()}
    for component in cluster.get("components", ()):
        decision = component.get("protonation_decision")
        if decision is None:
            continue
        targets = {residues[cluster_indices[index]] for index in component["indices"].values()
                   if index in cluster_indices}
        if len(targets) != 1:
            raise ValueError("a QM microstate does not map to one unique source residue")
        residue, = targets
        if residue.index in bound:
            raise ValueError("multiple QM microstates map to the same source residue")
        bound[residue.index] = (residue, decision)
    return bound


def _typing(forcefield: app.ForceField, topology: app.Topology) -> tuple[list[str], list[str]]:
    types, names = [], []
    try:
        templates = forcefield.getMatchingTemplates(topology)
    except ValueError:
        # getMatchingTemplates in OpenMM does not expose all native single/multi-residue patch matches.
        # The caller has already built the typed System, so preserve its numerical parameters.
        external = {residue.index: [] for residue in topology.residues()}
        for first, second in topology.bonds():
            if first.residue != second.residue:
                external[first.residue.index].append(first.name)
                external[second.residue.index].append(second.name)
        names = [
            f"native:{residue.name}:{','.join(sorted(external[residue.index]))}"
            for residue in topology.residues()
        ]
        return [f"{names[atom.residue.index]}:{atom.name}" for atom in topology.atoms()], names
    for residue, template in zip(topology.residues(), templates, strict=True):
        by_name = {atom.name: atom.type for atom in template.atoms}
        names.append(template.name)
        for atom in residue.atoms():
            types.append(by_name.get(atom.name, f"{template.name}:{atom.name}"))
    return types, names


class _SolvationModel:
    """Use the fitted charge and native LJ radii for Modeller's ion and overlap placement."""

    def __init__(self, forcefield, charges, origin):
        self.forcefield = forcefield
        self.charges = charges
        self.origin = origin

    def createSystem(self, topology, **kwargs):
        system = self.forcefield.createSystem(topology, **kwargs)
        force = nonbonded_force(system)
        atom_ids = _atom_lookup(topology, self.origin)
        charges = {atom_ids[identifier]: charge for identifier, charge in self.charges.items() if identifier in atom_ids}
        for index, (charge, sigma, epsilon) in enumerate(particle_parameters(system)):
            force.setParticleParameters(index, charges.get(index, charge), sigma, epsilon)
        return system


def _native_system(forcefield, topology, cutoff_nm):
    box = topology.getPeriodicBoxVectors()
    options = {"flexibleConstraints": True} if any(residue.name in WATER for residue in topology.residues()) else {}
    if box is None:
        return forcefield.createSystem(topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=True, **options)
    vectors = np.asarray(box.value_in_unit(NM))
    heights = [abs(np.linalg.det(vectors)) / np.linalg.norm(np.cross(vectors[(i + 1) % 3], vectors[(i + 2) % 3])) for i in range(3)]
    maximum = 0.49 * min(heights)
    cutoff = min(cutoff_nm, maximum)
    return forcefield.createSystem(
        topology, nonbondedMethod=app.PME, nonbondedCutoff=cutoff * NM,
        constraints=None, rigidWater=True, **options,
    )


def _align_rigid_water(system, positions):
    if not system.getNumConstraints() and not any(system.isVirtualSite(i) for i in range(system.getNumParticles())):
        return positions
    integrator = mm.VerletIntegrator(0.001)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("CPU"), {"Threads": "1"})
    try:
        context.setPositions(positions)
        context.applyConstraints(1e-8)
        context.computeVirtualSites()
        return context.getState(getPositions=True).getPositions(asNumpy=True)
    finally:
        del context, integrator


def _register_explicit_templates(forcefield, names: Mapping[str, str]) -> None:
    from openmm.app.internal import compiled

    match_templates = {residue: forcefield._templates[template] for residue, template in names.items()}

    def matcher(ff, residue, neighbors, ignore_external_bonds, ignore_extra_particles):
        template = match_templates.get(residue.name)
        if template is None:
            return None
        match = compiled.matchResidueToTemplate(
            residue, template, neighbors, ignore_external_bonds, ignore_extra_particles,
        )
        if match is None and not ignore_extra_particles:
            raise ValueError(f"{residue.name} {residue.id} does not match selected template {template.name}")
        return template if match is not None else None

    forcefield.registerTemplateMatcher(matcher)


def assemble_topology(
    source: Path,
    *,
    forcefield: str = "ff19sb",
    cluster: dict | None = None,
    parameters: dict | None = None,
    template_files: Sequence[Path] = (),
    residue_template_names: Mapping[str, str] | None = None,
    solvent_padding_nm: float | None = None,
    ionic_strength_molar: float = 0.0,
    neutralize: bool = True,
    positive_ion: str = "Na+",
    negative_ion: str = "Cl-",
    add_hydrogens: bool = True,
    ph: float | None = None,
    protonation_method: str = "auto",
    model_number: int = 1,
    cutoff_nm: float = 1.0,
    bond_coordination: bool = False,
    metal_model: str = "auto",
    metal_site_models: Mapping[int, str] | None = None,
) -> TopologyIR:
    """Build a typed system with mapped patches and one-based metal site overrides."""
    source = Path(source)
    family = normalize_forcefield(forcefield)
    xml, water_file, water_name, packing_model, coulomb14, lj14 = _FAMILIES[family]
    if parameters is not None and cluster is None:
        raise ValueError("an atom-mapped cluster is required when fitted parameters are supplied")
    if not isfinite(ionic_strength_molar) or ionic_strength_molar < 0:
        raise ValueError("ionic strength must be finite and nonnegative")
    if ionic_strength_molar and solvent_padding_nm is None:
        raise ValueError("ionic strength requires solvent padding")
    if not isfinite(cutoff_nm) or cutoff_nm <= 0:
        raise ValueError("cutoff must be positive")
    if solvent_padding_nm is not None and (not isfinite(solvent_padding_nm) or solvent_padding_nm <= 0):
        raise ValueError("solvent padding must be positive")
    from .protonation import cluster_microstate_records, record_template_protonation
    from .protonation import protonation_method as resolve_protonation_method

    if ph is None:
        ph = cluster.get("ph", 7.0) if cluster else 7.0
    if not isfinite(ph) or not 0 <= ph <= 14:
        raise ValueError("pH must be finite and between 0 and 14")
    cluster_method = cluster.get("protonation_method") if cluster else None
    method = resolve_protonation_method(cluster_method if protonation_method == "auto" and cluster_method
                                        else protonation_method)
    native_standard_state = ph == 7.0 and method in {"auto", "model"}
    if cluster:
        _validate_cluster(cluster)
    microstates = cluster_microstate_records(cluster)
    if microstates and cluster["ph"] != ph:
        raise ValueError(f"cluster microstates use pH {cluster['ph']:g}, different from assembly pH {ph:g}")
    patch_terms, fitted_atom_count = [], len(cluster["atoms"]) if cluster else 0
    if parameters:
        patch_terms, fitted_atom_count = _validate_patch(parameters, cluster, family)
    custom_parameters = cluster or parameters or template_files or residue_template_names
    residue_aliases = None
    if family == "amber19sb" and not custom_parameters:
        from ._d_alanine import FF19SB_D_RESIDUE_ALIASES

        residue_aliases = FF19SB_D_RESIDUE_ALIASES
    topology, positions, source_records, cluster_ids, coordination, covalent = _read_topology(
        source, model_number, cluster, residue_names=residue_aliases,
    )
    has_d_residues = residue_aliases and any(row["resname"] in residue_aliases for row in source_records.values())
    metal_overrides = metal_site_models or {}
    if metal_model == "12-6-4" or "12-6-4" in metal_overrides.values():
        from ._metal_1264 import select_centers
        from ._native_protein import assemble_amber_special

        if family != "amber19sb":
            raise ValueError("the available 12-6-4 parameter set requires ff19SB with OPC")
        if (custom_parameters or has_d_residues or covalent or bond_coordination or "bonded" in metal_overrides.values()
                or metal_model == "bonded" or not add_hydrogens or not native_standard_state
                or any(is_sugar(residue.name) for residue in topology.residues())):
            raise ValueError("OPC 12-6-4 currently requires native Amber solute and protonation templates "
                             "with noncovalent monatomic metal sites")
        centers = select_centers(topology, source_records, model=metal_model, overrides=metal_overrides,
                                 covalent=covalent)
        ir = assemble_amber_special(
            source, topology, positions, source_records, model_number=model_number, cutoff=cutoff_nm,
            padding=solvent_padding_nm, salt=ionic_strength_molar, neutralize=neutralize,
            positive=positive_ion, negative=negative_ion, centers=centers, coordination=coordination,
        )
        return record_template_protonation(ir, ph, "native Amber OPC 12-6-4 protein and ion templates")
    carbohydrate_links = [] if custom_parameters else glycan_links(topology)
    sulfated_sugars = not custom_parameters and any(r.name in SULFATED_SUGARS for r in topology.residues())
    if carbohydrate_links or sulfated_sugars:
        if has_d_residues:
            raise ValueError("combined Amber glycan and D-residue modeling requires a matched native topology")
        if coordination or metal_site_models or bond_coordination:
            raise ValueError("glycan assembly with metal coordination requires a compatible combined parameter template")
        if not add_hydrogens or not native_standard_state:
            raise ValueError("native glycan assembly currently uses the force fields' hydrogen assignment at their standard protonation state")
        ir = assemble_glycosylated(
            source, topology, positions, source_records, carbohydrate_links,
            family=family, model_number=model_number, cutoff=cutoff_nm, padding=solvent_padding_nm,
            salt=ionic_strength_molar, neutralize=neutralize, positive=positive_ion, negative=negative_ion,
        )
        return record_template_protonation(ir, ph, "force-field-specific native glycan assembly")
    if family == "amber19sb" and not custom_parameters:
        from ._native_protein import assemble_amber_special, has_native_amber_residues

        if has_native_amber_residues(topology) and add_hydrogens and native_standard_state and not (
            coordination or metal_site_models or bond_coordination or metal_model != "auto"
        ):
            ir = assemble_amber_special(
                source, topology, positions, source_records, model_number=model_number,
                cutoff=cutoff_nm, padding=solvent_padding_nm, salt=ionic_strength_molar,
                neutralize=neutralize, positive=positive_ion, negative=negative_ion,
            )
            return record_template_protonation(ir, ph, "native Amber modified residue templates")
    if family == "charmm36m" and not custom_parameters and any(r.name == "CRO" for r in topology.residues()):
        from ._charmm_chromophore import assemble_charmm_chromophore, has_charmm_chromophore

        if has_charmm_chromophore(topology) and add_hydrogens and native_standard_state and not (
            coordination or metal_site_models or bond_coordination or metal_model != "auto"
        ):
            ir = assemble_charmm_chromophore(
                source, topology, positions, source_records, model_number=model_number,
                cutoff=cutoff_nm, padding=solvent_padding_nm, salt=ionic_strength_molar,
                neutralize=neutralize, positive=positive_ion, negative=negative_ion,
            )
            return record_template_protonation(ir, ph, "native CHARMM chromophore template")
    if family == "charmm36m" and not custom_parameters:
        from ._native_charmm_protein import assemble_charmm_special, has_native_charmm_residues

        if has_native_charmm_residues(topology) and add_hydrogens and native_standard_state and not (
            coordination or metal_site_models or bond_coordination or metal_model != "auto"
        ):
            ir = assemble_charmm_special(
                source, topology, positions, source_records, model_number=model_number,
                cutoff=cutoff_nm, padding=solvent_padding_nm, salt=ionic_strength_molar,
                neutralize=neutralize, positive=positive_ion, negative=negative_ion,
            )
            return record_template_protonation(ir, ph, "native CHARMM modified residue templates")
    topology = split_nucleic_chain_records(topology)
    original_ids = {atom.index: atom.id for atom in topology.atoms()}
    original_indices = {identifier: index for index, identifier in original_ids.items()}
    original_sources = {original_indices[identifier]: record for identifier, record in source_records.items()}
    cluster_indices = {index: original_indices[identifier] for index, identifier in cluster_ids.items()}
    metal_plan = apply_metal_models(
        topology, coordination, covalent, original_sources,
        {index: full for index, full in cluster_indices.items() if index < fitted_atom_count},
        parameters or {}, metal_model, metal_site_models, bond_coordination,
    )
    origin = {_atom_key(atom): atom.id for atom in topology.atoms()}
    if len(origin) != topology.getNumAtoms():
        raise ValueError("the selected model has duplicate atom names within a residue")
    ff, template_diagnostics = _load_forcefield(xml, water_file, template_files, family)
    if residue_template_names:
        _register_explicit_templates(ff, residue_template_names)
    if family == "charmm36m":
        from ._charmm_histidine import register_charmm_histidines

        register_charmm_nucleic_templates(ff)
        register_charmm_histidines(ff)
    modeller = app.Modeller(topology, positions)
    removed_cyclic_terminal_hydrogens = 0
    protonation = None
    if add_hydrogens:
        from .protonation import add_planned_hydrogens, plan_protonation

        mapped_evidence = {}
        if cluster:
            for bond in cluster["bonds"]:
                first, second = bond["atoms"]
                if bond.get("kind") == "coordination" and first in cluster_indices and second in cluster_indices:
                    edge = pair(cluster_indices[first], cluster_indices[second])
                    mapped_evidence[edge] = {
                        "atoms": edge, "source": bond.get("source", "cluster mapping"),
                        "confidence": bond.get("confidence", "low"),
                    }
        bound_states = _cluster_microstate_constraints(cluster, topology, cluster_indices)
        declared = {f"{residue.chain.id}:{residue.id}{residue.insertionCode.strip()}": row["state"]
                    for residue, row in bound_states.values() if row["method"] == "user_override"}
        observed_atom_ids = set(source_records)
        plan = plan_protonation(
            topology, positions, ph=ph, method=method, overrides=declared,
            metal_contacts=[mapped_evidence.get(edge, edge) for edge in sorted(coordination)],
            bonded_contacts=metal_plan.bonds, observed_atom_ids=observed_atom_ids,
        )
        chosen = {row["residue_index"]: row["state"] for row in plan.report["sites"]}
        for index, (residue, row) in bound_states.items():
            if chosen.get(index) != row["state"]:
                raise ValueError(f"{residue.chain.id}:{residue.id}: QM cluster uses {row['state']}, "
                                 f"but assembly resolved {chosen.get(index)}. Rebuild the cluster from the prepared model")
        # OpenMM counts every pre-existing bonded hydrogen before filtering names
        # for an explicit variant. Regenerate provisional QM hydrogens where a
        # native variant supplies its own names, then remap to the same parent.
        provisional = [atom for atom in topology.atoms() if atom.id.startswith("cluster:")
                       and atom.element == app.element.hydrogen and plan.variants[atom.residue.index] is not None]
        if provisional:
            modeller.delete(provisional)
            for atom in provisional:
                del origin[_atom_key(atom)]
        protonation = add_planned_hydrogens(
            modeller, plan, platform=mm.Platform.getPlatformByName("Reference"), observed_atom_ids=observed_atom_ids,
        )
        removed_cyclic_terminal_hydrogens = _remove_closed_peptide_terminal_hydrogens(modeller, origin)
        protonation["renamed_generated_qm_hydrogens"] = _remap_generated_hydrogens(modeller, cluster, cluster_ids, origin)
        protonation["matched_qm_microstates"] = len(bound_states)
        protonation["qm_microstate_records"] = microstates
        if metal_plan.bonds:
            retained = _atom_lookup(modeller.topology, origin)
            fit_atoms = {original_ids[i] for term in metal_plan.bonds | metal_plan.angles for i in term}
            if fit_atoms - retained.keys():
                raise ValueError("automatic hydrogen placement removed a fitted metal-site atom; supply the explicitly protonated site")
            old_atoms = set(retained.values())
            sites = {retained[original_ids[i]] for bond in metal_plan.bonds for i in bond}
            for bond in modeller.topology.bonds():
                first, second = bond
                if (first.index in sites and second.index not in old_atoms) or (second.index in sites and first.index not in old_atoms):
                    raise ValueError("automatic hydrogen placement changed a bonded metal donor; supply the explicitly protonated site")
    if protonation is None:
        protonation = {
            "schema_version": 1, "ph": ph, "method": "deposited_hydrogens",
            "sites": [], "qm_microstate_records": microstates,
        }
    modeller.addExtraParticles(ff)
    relaxed_polymer_hydrogens = relax_added_nucleic_hydrogens(
        modeller, ff, lambda atom: _atom_key(atom) not in origin,
    ) if add_hydrogens else 0
    ion_counts = {}
    if solvent_padding_nm is not None:
        fitted_charges = {}
        if parameters:
            fitted_charges = {
                cluster_ids[row["atom"]]: float(row["charge_e"])
                for row in parameters.get("charges", []) if row["atom"] in cluster_ids
            }
        modeller.addSolvent(
            _SolvationModel(ff, fitted_charges, origin),
            model=packing_model,
            padding=solvent_padding_nm * NM,
            ionicStrength=ionic_strength_molar * unit.molar,
            neutralize=neutralize,
            positiveIon=positive_ion,
            negativeIon=negative_ion,
        )
        modeller.addExtraParticles(ff)
    topology = modeller.topology
    final_ids = _atom_lookup(topology, origin)
    final_indices = {index: final_ids[identifier] for index, identifier in original_ids.items() if identifier in final_ids}
    sources = {final_ids[identifier]: record for identifier, record in source_records.items() if identifier in final_ids}
    mapping = {index: final_ids[identifier] for index, identifier in cluster_ids.items() if identifier in final_ids}
    contacts = sorted(pair(final_indices[i], final_indices[j]) for i, j in coordination)
    diagnostics = template_diagnostics + _patch_mapping_diagnostics(patch_terms, cluster, mapping)
    system = _native_system(ff, topology, cutoff_nm)
    reference_types, template_names = _typing(ff, topology)
    fitted = (
        patch_system(system, topology, parameters, mapping, family, **metal_plan.patch_targets(final_indices))
        if parameters else set()
    )
    metal_sites = metal_plan.verify_and_report(system, final_indices, template_names, topology)
    diagnostics.extend(_verify_nbfix(system, parameters, mapping, reference_types))
    positions = _align_rigid_water(system, modeller.positions)
    stereochemistry = []
    if has_d_residues:
        from ._d_alanine import reflect_ff19sb_d_residues

        stereochemistry = reflect_ff19sb_d_residues(
            topology, system, positions, sources, reference_types, template_names,
        )
    structure = parmed_structure(topology, system, positions, reference_types, fitted)
    particles = particle_parameters(system)
    for residue in topology.residues():
        atoms = list(residue.atoms())
        if len(atoms) == 1 and atoms[0].index not in sources:
            ion_counts[residue.name] = ion_counts.get(residue.name, 0) + 1
    charge_total = sum(entry[0] for entry in particles)
    if abs(charge_total - round(charge_total)) > 1e-4:
        if metal_plan.bonds:
            raise ValueError(f"bonded metal model leaves a nonintegral whole-system charge of {charge_total:g} e")
        diagnostics.append({"level": "warning", "code": "nonintegral_system_charge", "charge_e": charge_total})
    if solvent_padding_nm is not None and neutralize and abs(charge_total) > 1e-4:
        diagnostics.append({"level": "warning", "code": "residual_charge_after_ion_placement", "charge_e": charge_total})
    provenance = {
        "source": str(source.resolve()),
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "model": model_number,
        "bonded_coordination": bool(metal_plan.bonds),
        "metal_model": metal_plan.requested_model,
        "metal_sites": metal_sites,
        "forcefield_xml": xml,
        "water_model": water_name,
        "water_and_ion_xml": water_file,
        "water_packing_template": packing_model if solvent_padding_nm is not None else None,
        "native_relaxed_polymer_hydrogens": relaxed_polymer_hydrogens,
        "removed_cyclic_terminal_hydrogens": removed_cyclic_terminal_hydrogens,
        "protonation": protonation,
        "d_residues": stereochemistry,
        "d_alanine": [item for item in stereochemistry if item["site"]["resname"] == "DAL"],
        "coulomb14_scale": coulomb14,
        "lj14_scale": lj14,
        "extra_template_files": [
            {"path": str(Path(path).resolve()), "sha256": sha256(Path(path).read_bytes()).hexdigest()} for path in template_files
        ],
        "solvation": {
            "padding_nm": solvent_padding_nm,
            "ionic_strength_molar": ionic_strength_molar,
            "neutralize": neutralize,
            "positive_ion": positive_ion,
            "negative_ion": negative_ion,
            "added_ions": ion_counts,
        },
        "fit": parameters or None,
        "expected_charge_e": 0.0 if solvent_padding_nm is not None and neutralize else round(charge_total),
        "openmm": mm.__version__,
        "parmed": parmed.__version__,
    }
    if stereochemistry:
        provenance["geometry_reference"] = "observed_atom_coordinates"
    return TopologyIR(topology, system, positions, structure, family, reference_types, template_names, sources, mapping, contacts, provenance, diagnostics)


def assemble_capped_cluster_topology(
    cluster: dict,
    *,
    forcefield: str = "ff19sb",
    template_files: Sequence[Path] = (),
    parameters: dict | None = None,
    bond_coordination: bool = False,
    metal_model: str = "auto",
    metal_site_models: Mapping[int, str] | None = None,
) -> TopologyIR:
    """Parameterize the explicit QM cluster graph as the dry MM comparison model."""
    from .protonation import cluster_microstate_records

    _validate_cluster(cluster)
    family = normalize_forcefield(forcefield)
    patch_terms, fitted_atom_count = _validate_patch(parameters, cluster, family) if parameters else ([], len(cluster["atoms"]))
    xml, water_file, water_name, _, coulomb14, lj14 = _FAMILIES[family]
    ff, template_diagnostics = _load_forcefield(xml, water_file, template_files, family)
    atoms = cluster["atoms"]
    groups = []
    for index, atom in enumerate(atoms):
        residue = atom.get("residue") or atom.get("source")
        if residue is None:
            raise ValueError(f"cluster atom {index} lacks a residue identity for native MM typing")
        group = (str(residue["chain"]), str(residue["residue"]), str(residue["resname"]))
        if atom.get("role") == "cap" and atom.get("cap_group"):
            group = group + (str(atom["cap_group"]),)
        groups.append(group)
    cap_hosts: dict[tuple, set[tuple]] = {}
    if family == "charmm36m":
        for bond in cluster.get("bonds", []):
            if bond.get("kind") == "coordination":
                continue
            first, second = bond["atoms"]
            for cap, host in ((first, second), (second, first)):
                if len(groups[cap]) == 4 and len(groups[host]) == 3 and groups[cap][2] in {"ACE", "NME", "CT3"}:
                    cap_hosts.setdefault(groups[cap], set()).add(groups[host])
        for index, group in enumerate(groups):
            if group in cap_hosts:
                hosts = cap_hosts[group]
                if len(hosts) != 1:
                    raise ValueError("a CHARMM terminal cap must have exactly one host residue")
                groups[index] = next(iter(hosts))

    grouped: dict[tuple, list[int]] = {}
    for index, group in enumerate(groups):
        grouped.setdefault(group, []).append(index)
    chains: dict[str, list[tuple]] = {}
    for group in grouped:
        chains.setdefault(group[0], []).append(group)
    topology = app.Topology()
    positions = []
    local_atoms = {}
    for chain_id, residue_groups in chains.items():
        chain = topology.addChain(chain_id)
        for group in residue_groups:
            _, residue_id, name = group[:3]
            residue = topology.addResidue("HOH" if name in WATER else name, chain, residue_id)
            for index in grouped[group]:
                atom = atoms[index]
                element = app.Element.getBySymbol(atom["element"])
                xyz = tuple(atom["position_angstrom"])
                if len(xyz) != 3 or not np.isfinite(xyz).all():
                    raise ValueError(f"invalid geometry for cluster atom {index}")
                local_atoms[index] = topology.addAtom(str(atom["name"]), element, residue, f"cluster:{index}")
                positions.append(mm.Vec3(*xyz))
    contacts, covalent = set(), set()
    for bond in cluster.get("bonds", []):
        first, second = (local_atoms[index] for index in bond["atoms"])
        if is_metal(first) or is_metal(second):
            contact = pair(first.index, second.index)
            contacts.add(contact)
            if bond.get("kind") == "covalent":
                covalent.add(contact)
            continue
        if bond.get("kind") == "coordination":
            raise ValueError("a coordination edge must include a metal atom")
        topology.addBond(first, second, order=bond.get("order"))

    # Keep the exact QM atom set. A comparison of unlike atom sets has no physical baseline.
    if len(list(topology.atoms())) != len(atoms):
        raise ValueError("MM cluster topology has a different atom count from the QM model")
    mapping = {index: atom.index for index, atom in local_atoms.items()}
    sources = {mapping[index]: atom["source"] for index, atom in enumerate(atoms) if atom.get("source")}
    local_indices = {index: index for index in range(len(atoms))}
    metal_plan = apply_metal_models(
        topology, contacts, covalent, sources, {index: full for index, full in mapping.items() if index < fitted_atom_count},
        parameters or {}, metal_model, metal_site_models, bond_coordination,
    )
    exact_positions = positions * ANGSTROM
    system = ff.createSystem(topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False)
    reference_types, template_names = _typing(ff, topology)
    diagnostics = template_diagnostics + _patch_mapping_diagnostics(patch_terms, cluster, mapping)
    fitted = (
        patch_system(system, topology, parameters, mapping, family, **metal_plan.patch_targets(local_indices))
        if parameters else set()
    )
    metal_sites = metal_plan.verify_and_report(system, local_indices, template_names, topology)
    diagnostics.extend(_verify_nbfix(system, parameters, mapping, reference_types))
    structure = parmed_structure(topology, system, exact_positions, reference_types, fitted)
    provenance = {
        "source": cluster.get("source"),
        "system_scope": "capped_cluster",
        "qm_microstate_records": cluster_microstate_records(cluster),
        "bonded_coordination": bool(metal_plan.bonds),
        "metal_model": metal_plan.requested_model,
        "metal_sites": metal_sites,
        "forcefield_xml": xml,
        "water_model": water_name,
        "water_and_ion_xml": water_file,
        "coulomb14_scale": coulomb14,
        "lj14_scale": lj14,
        "fit": parameters,
        "expected_charge_e": cluster.get("charge", round(sum(p[0] for p in particle_parameters(system)))),
        "openmm": mm.__version__,
        "parmed": parmed.__version__,
    }
    return TopologyIR(
        topology, system, exact_positions, structure, family, reference_types, template_names,
        sources, mapping, sorted(contacts), provenance, diagnostics,
    )


def with_positions(topology: TopologyIR, positions) -> TopologyIR:
    """Clone a built topology at another finite Cartesian geometry in the same atom order."""
    xyz = np.asarray(positions.value_in_unit(ANGSTROM) if unit.is_quantity(positions) else positions, dtype=float)
    if xyz.shape != topology.positions_angstrom.shape or not np.isfinite(xyz).all():
        raise ValueError("replacement positions must use the assembled atom order and contain finite coordinates")
    structure = topology.structure.copy(parmed.Structure)
    _fix_copied_water_frames(structure)
    structure.coordinates = xyz
    return replace(topology, positions=xyz * ANGSTROM, structure=structure)


def extract_reference_parameters(topology: TopologyIR, cluster: dict | None = None) -> dict[int, dict]:
    """Get charges and LJ values from the provenanced typed parent, in fit schema units."""
    parameters = particle_parameters(topology.system)
    if cluster is None:
        atom_map = {index: index for index in range(len(parameters))}
    else:
        atom_map = {}
        for index, atom in enumerate(cluster["atoms"]):
            source = atom.get("source")
            if atom.get("role") == "cap" and topology.provenance.get("system_scope") != "capped_cluster":
                continue
            if index in topology.cluster_atoms:
                atom_map[index] = topology.cluster_atoms[index]
            elif source:
                candidates = [full for full, record in topology.source_atoms.items() if _same_atom_identity(record, source)]
                if len(candidates) == 1:
                    atom_map[index] = candidates[0]
    return {
        index: {
            "type": topology.reference_types[full],
            "charge_e": parameters[full][0],
            "sigma_angstrom": 10 * parameters[full][1],
            "epsilon_kcal_mol": parameters[full][2] / KCAL_TO_KJ,
            "source": f"{topology.forcefield}:{topology.provenance['forcefield_xml']}",
        }
        for index, full in atom_map.items()
    }


def _serialize_ir(ir: TopologyIR) -> dict:
    coordinates = ir.positions_angstrom
    atoms = []
    types = {}
    for atom, (q, sigma, epsilon) in zip(ir.structure.atoms, particle_parameters(ir.system), strict=True):
        atoms.append({
            "index": atom.idx, "name": atom.name, "atomic_number": atom.atomic_number,
            "type": atom.type, "residue": atom.residue.idx, "mass_dalton": atom.mass,
            "charge_e": q, "position_angstrom": coordinates[atom.idx].tolist(),
            "source": ir.source_atoms.get(atom.idx),
        })
        types[atom.type] = {
            "parent_type": ir.reference_types[atom.idx],
            "sigma_angstrom": sigma * 10, "epsilon_kcal_mol": epsilon / KCAL_TO_KJ,
        }
    residues = [
        {
            "index": residue.idx, "name": residue.name, "chain": residue.chain, "number": residue.number,
            "insertion_code": residue.insertion_code, "template": ir.template_names[residue.idx],
            "atoms": [atom.idx for atom in residue.atoms],
        }
        for residue in ir.structure.residues
    ]
    templates = _residue_templates(ir, residues)
    exceptions = [
        {"atoms": list(key), "charge_product_e2": q, "sigma_angstrom": 10 * sigma, "epsilon_kcal_mol": epsilon / KCAL_TO_KJ}
        for key, (q, sigma, epsilon) in sorted(exception_parameters(ir.system).items())
    ]
    bonds = [
        {
            "atoms": [bond.atom1.idx, bond.atom2.idx], "order": bond.order,
            "length_angstrom": bond.type.req, "k_kcal_mol_angstrom2": 2 * bond.type.k,
            "interchain": bond.atom1.residue.chain != bond.atom2.residue.chain,
        }
        for bond in ir.structure.bonds if bond.type is not None
    ]
    angles = [
        {"atoms": [term.atom1.idx, term.atom2.idx, term.atom3.idx], "angle_degrees": term.type.theteq, "k_kcal_mol_rad2": 2 * term.type.k}
        for term in ir.structure.angles
    ]
    torsions = _serialized_torsions(ir.structure)
    return {
        "schema_version": 1, "forcefield": ir.forcefield, "atom_index_base": 0,
        "water_model": ir.provenance["water_model"],
        "total_charge_e": ir.charge_e, "atoms": atoms, "atom_types": types, "residues": residues,
        "residue_templates": templates, "bonds": bonds, "angles": angles,
        "torsions": torsions,
        "urey_bradleys": [
            {"atoms": [term.atom1.idx, term.atom2.idx], "length_angstrom": term.type.req, "k_kcal_mol_angstrom2": 2 * term.type.k}
            for term in ir.structure.urey_bradleys
        ],
        "harmonic_impropers": [
            {
                "atoms": [term.atom1.idx, term.atom2.idx, term.atom3.idx, term.atom4.idx],
                "angle_degrees": term.type.psi_eq, "k_kcal_mol_rad2": 2 * term.type.psi_k,
            }
            for term in ir.structure.impropers
        ],
        "cmaps": _serialized_cmaps(ir.system),
        "nonbonded_exceptions": exceptions,
        "nonbonded_pair_overrides": _pair_overrides(ir.structure),
        "constraints": [
            {"atoms": [i, j], "distance_angstrom": length.value_in_unit(ANGSTROM)}
            for i, j, length in (ir.system.getConstraintParameters(k) for k in range(ir.system.getNumConstraints()))
        ],
        "virtual_sites": _serialized_sites(ir.system),
        "box_lengths_angstrom_and_angles_degrees": ir.structure.box.tolist() if ir.structure.box is not None else None,
        "coordination_pairs": ir.coordination_pairs,
        "cluster_atom_map": {str(local): full for local, full in ir.cluster_atoms.items()},
        "provenance": ir.provenance, "diagnostics": ir.diagnostics,
    }


def _residue_templates(ir, residues):
    templates = {}
    for residue in residues:
        indices = residue["atoms"]
        atoms = [ir.structure.atoms[index] for index in indices]
        member_set = set(indices)
        atom_types = {atom.name: atom.type for atom in atoms}
        internal = sorted({
            tuple(sorted((atom.name, partner.name)))
            for atom in atoms for partner in atom.bond_partners if partner.idx in member_set
        })
        external = sorted({atom.name for atom in atoms if any(partner.idx not in member_set for partner in atom.bond_partners)})
        key = (residue["template"], tuple(atom_types.items()), tuple(internal), tuple(external))
        candidate = templates.get(key)
        if candidate is None:
            candidate = {
                "id": len(templates), "parent_template": residue["template"],
                "atom_types": atom_types, "internal_bonds": [list(group) for group in internal], "external_bond_atoms": external,
            }
            templates[key] = candidate
        residue["template_id"] = candidate["id"]
    return list(templates.values())


def _serialized_torsions(structure):
    terms = []
    for torsion in structure.dihedrals:
        entry = {
            "atoms": [torsion.atom1.idx, torsion.atom2.idx, torsion.atom3.idx, torsion.atom4.idx],
            "improper": torsion.improper,
            "scales_one_four": not torsion.ignore_end,
            "terms": [],
        }
        parameters = torsion.type if isinstance(torsion.type, parmed.topologyobjects.DihedralTypeList) else [torsion.type]
        for parameter in parameters:
            entry["terms"].append({
                "periodicity": parameter.per,
                "amplitude_kcal_mol": parameter.phi_k,
                "phase_degrees": parameter.phase,
            })
        terms.append(entry)
    return terms


def _serialized_cmaps(system):
    cmaps = []
    for force in system.getForces():
        if not isinstance(force, mm.CMAPTorsionForce):
            continue
        for index in range(force.getNumTorsions()):
            grid, *indices = force.getTorsionParameters(index)
            size, values = force.getMapParameters(grid)
            energies = np.asarray(values.value_in_unit(unit.kilocalorie_per_mole)).reshape(size, size).T
            cmaps.append({"torsions": [indices[:4], indices[4:]], "grid_kcal_mol": energies.tolist()})
    return cmaps


def _serialized_sites(system):
    result = []
    for index in range(system.getNumParticles()):
        if not system.isVirtualSite(index):
            continue
        site = system.getVirtualSite(index)
        if not isinstance(site, (mm.TwoParticleAverageSite, mm.ThreeParticleAverageSite)):
            raise ValueError("this virtual-site form lacks an exact unified representation")
        parents = [site.getParticle(k) for k in range(site.getNumParticles())]
        result.append({"atom": index, "parents": parents, "weights": [site.getWeight(k) for k in range(len(parents))]})
    return result


def _pair_overrides(structure):
    overrides = {}
    for atom in structure.atoms:
        for other, (rmin, epsilon, rmin14, epsilon14) in atom.atom_type.nbfix.items():
            overrides.setdefault(tuple(sorted((atom.type, other))), {
                "rmin_angstrom": rmin, "epsilon_kcal_mol": epsilon,
                "rmin_14_angstrom": rmin14, "epsilon_14_kcal_mol": epsilon14,
            })
    return [{"types": list(types), **data} for types, data in sorted(overrides.items())]


def _json_dump(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _sum_colocated_cmaps(structure) -> None:
    """Merge additive CMAP tables on identical atom paths for GROMACS."""
    terms = {}
    redundant = []
    for index, term in enumerate(structure.cmaps):
        path = tuple(getattr(term, f"atom{i}").idx for i in range(1, 6))
        previous = terms.setdefault(path, term)
        if previous is term:
            continue
        if previous.type.resolution != term.type.resolution:
            raise ValueError("colocated CMAP tables use incompatible grids")
        # The interpolating energy is linear in the tabulated amplitudes.
        grid = [first + second for first, second in zip(previous.type.grid, term.type.grid)]
        previous.type = parmed.topologyobjects.CmapType(term.type.resolution, grid)
        structure.cmap_types.append(previous.type)
        redundant.append(index)
    for index in reversed(redundant):
        structure.cmaps[index].delete()
        del structure.cmaps[index]
    if redundant:
        structure.cmap_types.claim()


def _gromacs_cmap_table(content, cmaps, include):
    """Write the CMAP grid attached to each ordered five-atom type sequence."""
    if not cmaps:
        return content
    tables = {}
    for term in cmaps:
        key = tuple(getattr(term, f"atom{i}").type for i in range(1, 6))
        resolution = term.type.resolution
        grid = tuple(term.type.grid)
        table = resolution, grid
        if key in tables and tables[key] != table:
            raise ValueError(f"distinct CMAP grids share the ordered GROMACS atom types {key}")
        tables[key] = table

    # ParmEd deduplicates reversed keys. grompp resolves the five types in order.
    start, marker, following = content.partition("[ cmaptypes ]")
    _, found, rest = following.partition(include)
    if not marker or not found:
        raise ValueError("could not locate the emitted GROMACS CMAP type table")
    rows = []
    for key, (resolution, grid) in tables.items():
        header = " ".join(key) + f"  1  {resolution}  {resolution}"
        blocks = [
            " ".join(str(value * KCAL_TO_KJ) for value in grid[offset:offset + 10])
            for offset in range(0, len(grid), 10)
        ]
        rows.append("\\\n".join([header, *blocks]))
    return start + marker + "\n\n" + "\n\n".join(rows) + "\n\n" + found + rest


def export_topology(
    topology: TopologyIR,
    output_dir: Path,
    *,
    formats: Sequence[str] = ("amber", "gromacs", "openmm"),
) -> dict:
    """Write all requested formats and the indexed IR for the same parameterized system."""
    selected = tuple(dict.fromkeys(formats))
    if not selected or set(selected) - {"amber", "gromacs", "openmm"}:
        raise ValueError("formats must contain amber, gromacs, and/or openmm")
    if "metal_1264" in topology.provenance and "gromacs" in selected:
        raise ValueError("GROMACS topology export cannot preserve the native Amber 12-6-4 Hamiltonian. "
                         "Export Amber or OpenMM.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir, prefix=".export-") as temp_dir:
        stage = Path(temp_dir)
        artifacts = {}
        if "amber" in selected:
            artifacts["amber"] = _export_amber(topology, stage)
        if "gromacs" in selected:
            separate = topology.structure.copy(parmed.Structure)
            _sum_colocated_cmaps(separate)
            _fix_copied_water_frames(separate)
            proper = [
                (term, min(indices, indices[::-1]))
                for term in separate.dihedrals if not term.improper
                for indices in [(term.atom1.idx, term.atom2.idx, term.atom3.idx, term.atom4.idx)]
            ]
            counts = Counter(key for _, key in proper)
            for term, key in proper:
                if counts[key] > 1 or isinstance(term.type, parmed.topologyobjects.DihedralTypeList) and len(term.type) > 1:
                    term.funct = 9
            explicit_pairs = topology.provenance.get("explicit_gromacs_14") or bool(
                {"glycosylation", "native_modified_protein"} & topology.provenance.keys()
            )
            if explicit_pairs:
                if topology.native_amber is None:
                    use_native_14_parameters(separate, topology.system)
                # The include carries explicit electrostatic and LJ terms for each native pair.
                separate.defaults = parmed.gromacs.GromacsTopologyFile().defaults
                separate.defaults.gen_pairs = "no"
            interface = parmed.gromacs.GromacsTopologyFile.from_structure(separate)
            gromacs_topology = stage / "system.top"
            include_file = stage / "system.itp"
            interface.write(str(gromacs_topology), parameters="inline", molfile=str(include_file))
            if explicit_pairs:
                include_file.write_text(
                    with_explicit_14_charges(include_file.read_text(encoding="utf-8"), interface), encoding="utf-8",
                )
            content = gromacs_topology.read_text(encoding="utf-8")
            include = f'#include "{include_file.resolve()}"'
            content = _gromacs_cmap_table(content, separate.cmaps, include)
            gromacs_topology.write_text(
                content.replace(include, '#include "system.itp"'),
                encoding="utf-8",
            )
            topology.structure.save(str(stage / "system.gro"), format="gro")
            artifacts["gromacs"] = {"topology": "system.top", "parameters": "system.itp", "coordinates": "system.gro"}
        if "openmm" in selected:
            (stage / "system.xml").write_text(mm.XmlSerializer.serialize(topology.system), encoding="utf-8")
            with (stage / "system.pdb").open("w", encoding="utf-8") as handle:
                app.PDBFile.writeFile(topology.topology, topology.positions, handle, keepIds=True)
            with (stage / "system.cif").open("w", encoding="utf-8") as handle:
                app.PDBxFile.writeFile(topology.topology, topology.positions, handle, keepIds=True)
            artifacts["openmm"] = {"system": "system.xml", "coordinates": "system.pdb", "coordinates_mmcif": "system.cif"}
        _json_dump(stage / "topology-ir.json", topology.to_dict())
        report = {
            "schema_version": 1, "forcefield": topology.forcefield,
            "water_model": topology.provenance["water_model"], "num_atoms": len(topology.structure.atoms),
            "total_charge_e": topology.charge_e, "topology_ir": "topology-ir.json", "artifacts": artifacts,
        }
        report["artifact_sha256"] = artifact_digests(stage, sorted(p.name for p in stage.iterdir()))
        _json_dump(stage / "export-report.json", report)
        staged = sorted(stage.iterdir(), key=lambda path: (path.name == "export-report.json", path.name))
        collisions = [path.name for path in staged if (output_dir / path.name).exists()]
        if collisions:
            raise FileExistsError(f"output directory already contains {', '.join(collisions)}")
        for path in staged:
            path.replace(output_dir / path.name)
    return report


def _export_amber(ir, stage):
    importer = parmed.amber.AmberParm if ir.forcefield == "amber19sb" else parmed.amber.ChamberParm
    if ir.native_amber is not None:
        model = copy(ir.native_amber)
        model.coordinates = ir.positions_angstrom
    else:
        model = importer.from_structure(ir.structure)
    _fix_copied_water_frames(model)
    model.save(str(stage / "system.prmtop"), overwrite=False)
    model.save(str(stage / "system.inpcrd"), format="rst7")
    ir.structure.save(str(stage / "system.mol2"), format="mol2")
    report = {
        "topology": "system.prmtop", "coordinates": "system.inpcrd",
        "molecule": "system.mol2",
        "representation": "prmtop" if ir.forcefield == "amber19sb" else "CHAMBER prmtop",
    }
    if ir.native_amber is None:
        # An frcmod can only use atom types, unlike the indexed engine topology.
        try:
            parameters = parmed.amber.AmberParameterSet.from_structure(ir.structure)
        except parmed.exceptions.ParameterError as exc:
            report["auxiliary_frcmod"] = {"status": "unavailable", "reason": str(exc)}
        else:
            parameters.write(str(stage / "system.frcmod"), title=f"UniProtFF {ir.forcefield} additive AMBER parameter records")
            report["parameters"] = "system.frcmod"
    return report


def _fix_copied_water_frames(model):
    """Detach source-list virtual children left by ParmEd's Amber topology copy."""
    current = {id(atom) for atom in model.atoms}
    for atom in model.atoms:
        atom.children = [child for child in atom.children if id(child) in current]

