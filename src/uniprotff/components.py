"""Named chemical templates from the wwPDB CCD, RDKit, and user SMILES."""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import gemmi
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds


_AMINO_ACIDS = dict(zip(
    ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
     "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"),
    "ARNDCQEGHILKMFPSTWYV",
))
_RESIDUE_ALIASES = {
    "ASH": "ASP", "CYM": "CYS", "CYX": "CYS", "GLH": "GLU",
    "HID": "HIS", "HIE": "HIS", "HIP": "HIS", "HSD": "HIS",
    "HSE": "HIS", "HSP": "HIS", "LYN": "LYS",
}
_MODIFIED_PARENTS = {
    "ALY": "LYS", "CSO": "CYS", "HYP": "PRO", "KCX": "LYS",
    "MLY": "LYS", "MSE": "MET", "SEP": "SER", "TPO": "THR", "PTR": "TYR",
}
_PTM_COMPONENTS = frozenset(("ALY", "CSO", "HYP", "KCX", "MLY", "SEP", "TPO", "PTR"))
_CCD_ORDERS = {"SING": 1.0, "DOUB": 2.0, "TRIP": 3.0, "QUAD": 4.0, "AROM": 1.5}
_RDKIT_ORDERS = {
    1.0: Chem.BondType.SINGLE, 1.5: Chem.BondType.AROMATIC, 2.0: Chem.BondType.DOUBLE,
    3.0: Chem.BondType.TRIPLE, 4.0: Chem.BondType.QUADRUPLE,
}


@dataclass(frozen=True)
class TemplateAtom:
    element: str
    formal_charge: int = 0
    explicit_h_count: int = 0
    aliases: tuple[str, ...] = ()
    radical_electrons: int = 0


@dataclass(frozen=True)
class Component:
    name: str
    component_type: str
    parent: str | None
    atoms: dict[str, TemplateAtom]
    bonds: tuple[tuple[str, str, float], ...]
    source: str

    @property
    def peptide(self) -> bool:
        return "PEPTIDE" in self.component_type.upper()


def standard_parent(name: str) -> str | None:
    if name in _AMINO_ACIDS:
        return name
    return _RESIDUE_ALIASES.get(name) or _MODIFIED_PARENTS.get(name)


def is_known_ptm(name: str) -> bool:
    return name in _PTM_COMPONENTS


def _value(row: dict, key: str, default: str = "") -> str:
    value = row.get(key)
    return value if isinstance(value, str) and value not in ("", ".", "?") else default


def _rows(block: gemmi.cif.Block, category: str) -> list[dict]:
    columns = block.get_mmcif_category(category)
    return [dict(zip(columns, values)) for values in zip(*columns.values())]


def _components_in_block(block: gemmi.cif.Block, source: str) -> dict[str, Component]:
    atoms = defaultdict(dict)
    bonds = defaultdict(list)
    metadata = {}
    default_name = block.name.removeprefix("comp_").upper()

    for row in _rows(block, "_chem_comp."):
        name = _value(row, "id", default_name).upper()
        parent = _value(row, "mon_nstd_parent_comp_id").upper()
        metadata[name] = (_value(row, "type"), parent or None)

    for row in _rows(block, "_chem_comp_atom."):
        name = _value(row, "comp_id", default_name).upper()
        atom_name = _value(row, "atom_id")
        symbol = _value(row, "type_symbol").capitalize()
        if not atom_name or not symbol:
            continue
        charge_text = _value(row, "charge", _value(row, "pdbx_formal_charge", "0"))
        try:
            charge = int(charge_text)
        except ValueError as exc:
            raise ValueError(f"{source}: invalid charge {charge_text!r} for {name}:{atom_name}") from exc
        alias = _value(row, "alt_atom_id")
        atoms[name][atom_name] = TemplateAtom(symbol, charge, aliases=(alias,) if alias and alias != atom_name else ())

    for row in _rows(block, "_chem_comp_bond."):
        name = _value(row, "comp_id", default_name).upper()
        first, second = _value(row, "atom_id_1"), _value(row, "atom_id_2")
        order = _value(row, "value_order", _value(row, "type", "SING")).upper()
        order = {"SINGLE": "SING", "DOUBLE": "DOUB", "TRIPLE": "TRIP", "AROMATIC": "AROM"}.get(order, order)
        if first and second:
            # Keep unfamiliar orders visible until this particular component is used.
            bonds[name].append((first, second, _CCD_ORDERS.get(order, 0.0)))

    return {
        name: Component(name, *metadata.get(name, ("", None)), atoms[name], tuple(bonds[name]), source)
        for name in sorted(atoms.keys() | metadata.keys())
    }


class ComponentLibrary:
    """Resolve an external CCD file/directory and definitions embedded in the input."""

    def __init__(self, structure: Path, ccd_path: Path | None = None):
        self._external = {}
        self._directory = None
        self._embedded = {}
        self._document = None
        if structure.name.lower().endswith((".cif", ".cif.gz", ".mmcif", ".mmcif.gz")):
            for block in gemmi.cif.read(str(structure)):
                self._embedded.update(_components_in_block(block, f"embedded CCD:{structure.name}"))
        if ccd_path is None:
            configured = os.environ.get("UNIPROTFF_CCD")
            project_cache = Path(__file__).resolve().parents[2] / "downloads" / "ccd"
            if configured:
                ccd_path = Path(configured)
            elif project_cache.is_dir():
                ccd_path = project_cache
        if ccd_path is not None:
            path = Path(ccd_path)
            if path.is_dir():
                self._directory = path
            else:
                document = gemmi.cif.read(str(path))
                self._filename = path.name
                if len(document) == 1:
                    self._external = _components_in_block(document.sole_block(), f"CCD:{path.name}")
                else:
                    self._document = document

    @staticmethod
    def _read_file(path: Path) -> dict:
        return {
            component_id: definition
            for block in gemmi.cif.read(str(path))
            for component_id, definition in _components_in_block(block, f"CCD:{path.name}").items()
        }

    def lookup(self, name: str) -> Component | None:
        name = name.upper()
        if self._document is not None and name not in self._external:
            block = self._document.find_block(name)
            if block is None:
                block = self._document.find_block(f"comp_{name}")
            if block is not None:
                self._external.update(_components_in_block(block, f"CCD:{self._filename}"))
        if self._directory is not None and name not in self._external and name.isalnum():
            for path in (self._directory / f"{name}.cif", self._directory / name[0].lower() / f"{name}.cif"):
                if path.is_file():
                    self._external.update(self._read_file(path))
                    break
        external = self._external.get(name)
        embedded = self._embedded.get(name)
        if external and external.atoms:
            return external
        return embedded or external


@lru_cache(maxsize=None)
def _standard_component(parent: str) -> Component:
    molecule = Chem.MolFromSequence(_AMINO_ACIDS[parent])
    names = [atom.GetPDBResidueInfo().GetName().strip() for atom in molecule.GetAtoms()]
    atoms = {
        name: TemplateAtom(atom.GetSymbol(), atom.GetFormalCharge(), atom.GetNumExplicitHs())
        for name, atom in zip(names, molecule.GetAtoms())
    }
    atoms["O"] = TemplateAtom("O", aliases=("OT1", "O1"))
    atoms["OXT"] = TemplateAtom("O", aliases=("OT2", "O2"))
    bonds = tuple(
        (names[bond.GetBeginAtomIdx()], names[bond.GetEndAtomIdx()], bond.GetBondTypeAsDouble())
        for bond in molecule.GetBonds()
    )
    return Component(parent, "L-PEPTIDE LINKING", None, atoms, bonds, "RDKit amino-acid template")


def protein_component(name: str) -> Component | None:
    parent = standard_parent(name)
    if parent is None:
        return None
    template = _standard_component(parent)
    if name == "MSE":
        mapping = {"SD": "SE"}
        return Component(
            "MSE", template.component_type, "MET",
            {mapping.get(atom, atom): TemplateAtom("Se") if atom == "SD" else value for atom, value in template.atoms.items()},
            tuple((mapping.get(a, a), mapping.get(b, b), order) for a, b, order in template.bonds),
            "RDKit methionine template with the selenomethionine substitution",
        )
    if name in _MODIFIED_PARENTS:
        return None
    return template


def _coordinate_molecule(sites: list) -> Chem.Mol:
    graph = Chem.RWMol()
    conformer = Chem.Conformer(len(sites))
    for offset, site in enumerate(sites):
        graph.AddAtom(Chem.Atom(site.element))
        conformer.SetAtomPosition(offset, site.position)
    graph.AddConformer(conformer)
    rdDetermineBonds.DetermineConnectivity(graph)
    return graph


def _named_molecule(molecule: Chem.Mol, names: list[str], name: str, source: str) -> Component:
    atoms = {
        atom_name: TemplateAtom(atom.GetSymbol(), atom.GetFormalCharge(), atom.GetNumExplicitHs(),
                                radical_electrons=atom.GetNumRadicalElectrons())
        for atom_name, atom in zip(names, molecule.GetAtoms())
    }
    bonds = tuple(
        (names[bond.GetBeginAtomIdx()], names[bond.GetEndAtomIdx()], bond.GetBondTypeAsDouble())
        for bond in molecule.GetBonds()
    )
    return Component(name, "", None, atoms, bonds, source)


def _match_reference(name: str, sites: list, template: Chem.Mol, mapping: dict | None = None) -> list[str]:
    heavy_sites = [site for site in sites if site.element != "H"]
    if template.GetNumAtoms() != len(heavy_sites):
        raise ValueError(f"{name}: the template and the selected residue have different heavy-atom counts")

    if mapping is None:
        coordinate_graph = _coordinate_molecule(heavy_sites)
        query = Chem.RWMol()
        for atom in template.GetAtoms():
            query.AddAtom(Chem.AtomFromSmarts(f"[#{atom.GetAtomicNum()}]"))
        for bond in template.GetBonds():
            query.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), Chem.BondType.SINGLE)
        if coordinate_graph.GetNumBonds() != query.GetNumBonds():
            raise ValueError(f"{name}: reference connectivity disagrees with the coordinates. Supply a mapped template.")
        matches = coordinate_graph.GetSubstructMatches(query, uniquify=False, maxMatches=4096)
        if not matches:
            raise ValueError(f"{name}: reference connectivity disagrees with the coordinates. Supply a mapped template.")
        signatures = {
            (
                tuple(sorted((match[i], atom.GetFormalCharge(), atom.GetNumExplicitHs(), atom.GetNumRadicalElectrons())
                             for i, atom in enumerate(template.GetAtoms()))),
                tuple(sorted((min(match[b.GetBeginAtomIdx()], match[b.GetEndAtomIdx()]),
                              max(match[b.GetBeginAtomIdx()], match[b.GetEndAtomIdx()]), b.GetBondTypeAsDouble())
                             for b in template.GetBonds())),
            )
            for match in matches
        }
        if len(signatures) != 1 or len(matches) == 4096:
            raise ValueError(f"{name}: multiple chemically distinct template assignments. Supply atom_mapping.")
        names = [heavy_sites[index].name for index in min(matches)]
    else:
        if not isinstance(mapping, dict) or set(mapping) != {site.name for site in heavy_sites}:
            raise ValueError(f"{name}: atom_mapping must give every observed heavy atom a SMILES atom index")
        indices = list(mapping.values())
        if any(type(index) is not int for index in indices) or set(indices) != set(range(len(heavy_sites))):
            raise ValueError(f"{name}: atom_mapping indices must be a zero-based permutation")
        names = sorted(mapping, key=mapping.__getitem__)
    elements = {site.name: site.element for site in heavy_sites}
    if any(elements[atom_name] != atom.GetSymbol() for atom_name, atom in zip(names, template.GetAtoms())):
        raise ValueError(f"{name}: a SMILES atom_mapping changes an observed atom element")
    return names


def smiles_component(name: str, sites: list, specification: str | dict) -> Component:
    if isinstance(specification, str):
        specification = {"smiles": specification}
    if not isinstance(specification, dict) or not isinstance(specification.get("smiles"), str):
        raise ValueError(f"{name}: expected a SMILES string or an object containing smiles")
    template = Chem.MolFromSmiles(specification["smiles"])
    if template is None or len(Chem.GetMolFrags(template)) != 1:
        raise ValueError(f"{name}: SMILES must describe one valid connected molecule")
    template = Chem.RemoveHs(template)
    names = _match_reference(name, sites, template, specification.get("atom_mapping"))
    return _named_molecule(template, names, name, "RDKit user SMILES template")


def match_ccd_component(component: Component, sites: list) -> Component:
    """Match a CCD ligand whose source atom labels differ from its reference labels."""
    reference = Chem.RWMol()
    indices = {}
    for name, record in component.atoms.items():
        atom = Chem.Atom(record.element)
        atom.SetFormalCharge(record.formal_charge)
        indices[name] = reference.AddAtom(atom)
    for first, second, order in component.bonds:
        if order not in _RDKIT_ORDERS:
            raise ValueError(f"{component.name}: unsupported reference bond order in {component.source}")
        reference.AddBond(indices[first], indices[second], _RDKIT_ORDERS[order])
        if order == 1.5:
            reference.GetAtomWithIdx(indices[first]).SetIsAromatic(True)
            reference.GetAtomWithIdx(indices[second]).SetIsAromatic(True)
    try:
        Chem.SanitizeMol(reference)
        heavy = Chem.RemoveHs(reference)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"{component.name}: cannot use the differently labeled reference graph: {exc}") from exc
    names = _match_reference(component.name, sites, heavy)
    return _named_molecule(heavy, names, component.name, f"{component.source} matched by connectivity")


def inferred_component(name: str, sites: list, charge: int = 0) -> Component:
    if not any(site.element == "H" for site in sites):
        raise ValueError(
            f"{name}: a component with missing hydrogens needs a CCD definition or SMILES template "
            "to assign chemical bond orders and protonation"
        )
    molecule = _coordinate_molecule(sites)
    try:
        rdDetermineBonds.DetermineBondOrders(molecule, charge=charge)
        Chem.SanitizeMol(molecule)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"{name}: cannot assign bond orders at charge {charge}. Supply a CCD or SMILES template.") from exc
    if len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError(f"{name}: coordinate-derived component is disconnected. Supply a CCD or SMILES template.")
    return _named_molecule(molecule, [site.name for site in sites], name, "RDKit coordinate bond-order assignment")
