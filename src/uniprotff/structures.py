"""Read source atom identities and isolate complete, unlinked residues."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

import gemmi

from ._glycan_graph import add_branch_connections, connection_source


@dataclass(frozen=True)
class Atom:
    element: str
    position_angstrom: tuple[float, float, float]
    source: dict[str, object]


@dataclass(frozen=True)
class ResidueId:
    chain: str
    residue: str
    resname: str


@dataclass(frozen=True)
class Link:
    kind: str
    source: str
    first: ResidueId | None
    first_atom: str
    second: ResidueId | None
    second_atom: str
    symmetry: str = "Unknown"
    first_altloc: str | None = None
    second_altloc: str | None = None

    def crosses(self, residue: ResidueId) -> bool:
        return residue in (self.first, self.second) and (
            self.first != self.second or self.symmetry == "Different"
        )


def _read_model(path: Path, model_number: int) -> tuple[gemmi.Structure, gemmi.Model]:
    structure = gemmi.read_structure(str(path), merge_chain_parts=False)
    if not 1 <= model_number <= len(structure):
        raise ValueError(f"model {model_number} is outside the available range 1–{len(structure)}")
    structure.setup_entities()
    model = structure[model_number - 1]
    add_branch_connections(path, structure, model)
    return structure, model


def _identity(chain: gemmi.Chain, residue: gemmi.Residue) -> ResidueId:
    return ResidueId(chain.name, str(residue.seqid), residue.name)


def _category(residue: gemmi.Residue) -> str:
    known = gemmi.find_tabulated_residue(residue.name)
    if residue.is_water():
        return "water"
    if known.is_amino_acid():
        return "protein" if known.is_standard() else "modified_amino_acid"
    if residue.entity_type == gemmi.EntityType.Polymer or residue.het_flag == "A":
        return "other_polymer"
    elements = {atom.element.name for atom in residue}
    if len(elements) == 1 and gemmi.Element(next(iter(elements))).is_metal:
        return "metal"
    return "ligand"


def _altloc(value: str) -> str:
    label = value.strip("\0 ")
    return "" if label in {".", "?"} else label


def _choose_altloc(records: Iterable[tuple[str, str, float]], preferred: str | None) -> str | None:
    names: dict[str, set[str]] = defaultdict(set)
    occupancy: Counter = Counter()
    for name, label, value in records:
        if label:
            names[label].add(name)
            occupancy[label] += value if isfinite(value) else 0.0
    if preferred in names:
        return preferred
    return min(names, key=lambda label: (-len(names[label]), -occupancy[label], label), default=None)


def _same_atom_identity(record: dict, expected: dict) -> bool:
    fields = ("chain", "residue", "resname", "atom", "model", "altloc")
    return all(record.get(key) == expected[key] for key in fields if key in expected)


def _alternates(residue: gemmi.Residue) -> list[str]:
    return sorted({_altloc(atom.altloc) for atom in residue} - {""})


def _links(structure: gemmi.Structure, model: gemmi.Model) -> list[Link]:
    links = []
    for connection in structure.connections:
        first, second = connection.partner1, connection.partner2
        links.append(
            Link(
                connection.type.name,
                connection_source(structure, connection),
                ResidueId(first.chain_name, str(first.res_id.seqid), first.res_id.name),
                first.atom_name,
                ResidueId(second.chain_name, str(second.res_id.seqid), second.res_id.name),
                second.atom_name,
                connection.asu.name,
                first_altloc=_altloc(first.altloc) or None,
                second_altloc=_altloc(second.altloc) or None,
            )
        )

    if not structure.conect_map:
        return links

    by_serial: dict[int, list[tuple[ResidueId, str, str | None]]] = defaultdict(list)
    for chain in model:
        for residue in chain:
            identity = _identity(chain, residue)
            for atom in residue:
                by_serial[atom.serial].append((identity, atom.name, _altloc(atom.altloc) or None))
    bonds = {
        tuple(sorted((first, second)))
        for first, partners in structure.conect_map.items()
        for second in partners
        if first != second
    }
    for first, second in sorted(bonds):
        first_atoms = by_serial.get(first) or [(None, str(first), None)]
        second_atoms = by_serial.get(second) or [(None, str(second), None)]
        for first_id, first_name, first_alt in first_atoms:
            for second_id, second_name, second_alt in second_atoms:
                if first_id != second_id:
                    links.append(Link("Conect", "CONECT", first_id, first_name, second_id, second_name,
                                      first_altloc=first_alt, second_altloc=second_alt))
    return links


def inspect_structure(path: Path, model_number: int = 1) -> dict[str, object]:
    structure, model = _read_model(path, model_number)
    residues = []
    for chain in model:
        for residue in chain:
            residues.append(
                {
                    **asdict(_identity(chain, residue)),
                    "category": _category(residue),
                    "atom_records": len(residue),
                    "altlocs": _alternates(residue),
                }
            )
    return {
        "source": str(path.resolve()),
        "format": structure.input_format.name,
        "model": model_number,
        "model_count": len(structure),
        "residue_counts": dict(Counter(residue["category"] for residue in residues)),
        "residues": residues,
        "connections": [asdict(link) for link in _links(structure, model)],
    }


def isolate_residue(
    path: Path,
    *,
    chain_name: str,
    seqid: str,
    resname: str | None = None,
    model_number: int = 1,
    altloc: str | None = None,
) -> list[Atom]:
    structure, model = _read_model(path, model_number)
    candidates = []
    model_atom_index = 0
    for chain in model:
        for residue in chain:
            identity = _identity(chain, residue)
            if identity.chain == chain_name and identity.residue == seqid:
                if resname is None or identity.resname == resname:
                    candidates.append((identity, residue, model_atom_index))
            model_atom_index += len(residue)
    if not candidates:
        raise ValueError(f"no residue {chain_name!r} {seqid} {resname or ''} in model {model_number}")
    if len(candidates) > 1:
        raise ValueError("residue selection is ambiguous. Select --resname or provide a single conformer")

    identity, residue, first_index = candidates[0]
    category = _category(residue)
    if category not in {"ligand", "water", "metal"}:
        raise ValueError(f"{identity.resname} is classified as {category}. Provide a separately prepared QM cluster")
    alternates = _alternates(residue)
    if altloc is not None and altloc not in alternates:
        raise ValueError(f"altloc {altloc!r} is absent. Available labels: {', '.join(alternates) or '(none)'}")
    if altloc is None and len(alternates) > 1:
        raise ValueError(f"multiple conformers are present. Select --altloc from {', '.join(alternates)}")
    chosen = altloc or next(iter(alternates), "")
    for link in _links(structure, model):
        if link.kind == "Hydrog" or not link.crosses(identity):
            continue
        endpoints = ((link.first, link.first_altloc), (link.second, link.second_altloc))
        if any(site == identity and label and label != chosen for site, label in endpoints):
            continue
        raise ValueError(
            f"{identity.resname} has an external {link.kind} connection ({link.source}). "
            "Provide a separately prepared QM cluster with the bonded or coordinating atoms"
        )
    atoms = []
    names = set()
    for offset, atom in enumerate(residue, start=1):
        label = _altloc(atom.altloc)
        if label and label != chosen:
            continue
        if atom.name in names:
            raise ValueError(f"duplicate atom name {atom.name!r} in the selected conformer")
        names.add(atom.name)
        atoms.append(
            Atom(
                atom.element.name,
                (atom.pos.x, atom.pos.y, atom.pos.z),
                {
                    **asdict(identity),
                    "model": model_number,
                    "model_atom_index": first_index + offset,
                    "atom": atom.name,
                    "altloc": label or None,
                    "serial": atom.serial,
                },
            )
        )
    if names != {atom.name for atom in residue}:
        raise ValueError(f"altloc {chosen!r} has missing atom names. Supply a complete QM geometry")
    return atoms


def atomic_numbers(atoms: list[Atom]) -> list[int]:
    if not atoms:
        raise ValueError("the QM geometry has no atoms")
    numbers = []
    for atom in atoms:
        element = gemmi.Element(atom.element)
        if element.atomic_number == 0 or element.name == "D":
            raise ValueError(f"unsupported element or isotope in the QM geometry: {atom.element!r}")
        if not all(isfinite(coordinate) for coordinate in atom.position_angstrom):
            raise ValueError(f"invalid Cartesian coordinates for {atom.source}")
        numbers.append(element.atomic_number)
    return numbers
