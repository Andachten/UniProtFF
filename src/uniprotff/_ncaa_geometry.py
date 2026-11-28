"""Place missing modified-residue atoms in an observed local CCD frame."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem

from .components import _RDKIT_ORDERS, _components_in_block, _rows, _value
from .storage import digest_file


_STEREO = {
    "MSE": {"CA": "S"}, "ALY": {"CA": "S"},
    "DAL": {"CA": "R"}, "HYP": {"CA": "S", "CG": "R"},
}
REPAIRABLE_NCAA = frozenset(_STEREO)
_CIF_SUFFIXES = (".cif", ".mmcif", ".pdbx", ".cif.gz", ".mmcif.gz", ".pdbx.gz")
_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ResidueGeometry:
    elements: dict[str, gemmi.Element]
    coordinates: dict[str, np.ndarray]
    aliases: dict[str, str]
    neighbors: dict[str, set[str]]
    chiral_centers: dict[str, str]
    path: Path
    sha256: str


def _validate_ideal_cip(component, positions, expected):
    """Check the ideal geometry independently of its declared R/S fields."""
    builder = Chem.RWMol()
    indices = {}
    for name in positions:
        data = component.atoms[name]
        atom = Chem.Atom(data.element)
        atom.SetFormalCharge(data.formal_charge)
        indices[name] = builder.AddAtom(atom)
    for first, second, order in component.bonds:
        if first in indices and second in indices:
            builder.AddBond(indices[first], indices[second], _RDKIT_ORDERS[order])
    molecule = builder.GetMol()
    Chem.SanitizeMol(molecule)
    conformer = Chem.Conformer(molecule.GetNumAtoms())
    conformer.Set3D(True)
    for name, index in indices.items():
        conformer.SetAtomPosition(index, tuple(positions[name]))
    molecule.AddConformer(conformer)
    Chem.AssignStereochemistryFrom3D(molecule)
    for name, label in expected.items():
        atom = molecule.GetAtomWithIdx(indices[name])
        if not atom.HasProp("_CIPCode") or atom.GetProp("_CIPCode") != label:
            raise ValueError(f"RDKit assigns stereochemistry inconsistent with the CCD label {name}={label}")


def _from_block(block, code: str, path: Path, digests: dict) -> ResidueGeometry | None:
    default = block.name.removeprefix("comp_").upper()
    rows = {row["atom_id"]: row for row in _rows(block, "_chem_comp_atom.")
            if _value(row, "comp_id", default).upper() == code and "atom_id" in row}
    if not rows or not any("pdbx_model_Cartn_x_ideal" in row for row in rows.values()):
        return None
    component = _components_in_block(block, str(path))[code]
    if not component.peptide:
        raise ValueError("CCD component is not a peptide-linking residue")
    heavy = {name: gemmi.Element(atom.element) for name, atom in component.atoms.items()
             if not gemmi.Element(atom.element).is_hydrogen}
    all_coordinates = {
        name: np.asarray([gemmi.cif.as_number(str(rows[name].get(f"pdbx_model_Cartn_{axis}_ideal", "?")))
                          for axis in "xyz"]) for name in heavy
    }
    if not heavy or any(element.atomic_number == 0 for element in heavy.values()) or not all(
        np.isfinite(point).all() for point in all_coordinates.values()
    ):
        raise ValueError("CCD does not supply finite ideal coordinates and elements for all heavy atoms")
    elements = {name: element for name, element in heavy.items()
                if _value(rows[name], "pdbx_leaving_atom_flag").upper() != "Y" and name != "OXT"}
    coordinates = {name: all_coordinates[name] for name in elements}
    aliases = {alias: name for name in elements for alias in component.atoms[name].aliases if alias not in elements}
    neighbors = {name: set() for name in elements}
    for first, second, order in component.bonds:
        if first in neighbors and second in neighbors:
            if order <= 0:
                raise ValueError("CCD contains an unsupported internal bond order")
            neighbors[first].add(second)
            neighbors[second].add(first)
    if not neighbors or any(not adjacent for adjacent in neighbors.values()):
        raise ValueError("CCD heavy-bond graph is incomplete")
    chiral_centers = {name: _value(rows[name], "pdbx_stereo_config") for name in elements
                     if _value(rows[name], "pdbx_stereo_config") in {"R", "S"}}
    if chiral_centers != _STEREO[code]:
        raise ValueError("CCD stereochemical annotations differ from the supported residue")
    _validate_ideal_cip(component, all_coordinates, chiral_centers)
    for center in chiral_centers:
        if len(neighbors[center]) not in (3, 4) or abs(_signed_volume(center, neighbors, coordinates)) < 0.15:
            raise ValueError(f"CCD ideal coordinates do not resolve the chirality at {center}")
    if path not in digests:
        digests[path] = digest_file(path)
    return ResidueGeometry(elements, coordinates, aliases, neighbors, chiral_centers, path, digests[path])


def load_ncaa_geometry(source: Path, codes: set[str], ccd_path: Path | None = None) -> tuple[dict, dict]:
    """Resolve ideal heavy-atom geometries through the project's CCD conventions."""
    default = _ROOT / "downloads" / "ccd"
    library = Path(ccd_path or os.environ.get("UNIPROTFF_CCD") or default).expanduser().resolve()
    requested = codes & REPAIRABLE_NCAA
    templates, unavailable, documents, digests = {}, {}, {}, {}
    for code in sorted(requested):
        external = (library / f"{code}.cif", library / code[0].lower() / f"{code}.cif") if library.is_dir() else (library,)
        paths = (*external, source) if source.name.lower().endswith(_CIF_SUFFIXES) else external
        for path in paths:
            if not path.is_file():
                continue
            try:
                if path not in documents:
                    documents[path] = gemmi.cif.read(str(path))
                document = documents[path]
                named = document.find_block(code)
                if named is None:
                    named = document.find_block(f"comp_{code}")
                for block in (named,) if named is not None else document:
                    if geometry := _from_block(block, code, path, digests):
                        templates[code] = geometry
                        break
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                unavailable[code] = str(exc)
                break
            if code in templates:
                break
        if code not in templates:
            unavailable.setdefault(code, f"no ideal CCD coordinates for {code} under {library}")
    return templates, unavailable


def _shells(neighbors: dict, seeds: set):
    visited = set()
    shell = set(seeds)
    while shell:
        yield shell
        visited.update(shell)
        shell = set().union(*(neighbors[name] for name in shell)) - visited


def _signed_volume(center: str, neighbors: dict, positions: dict) -> float:
    points = [positions[atom] for atom in sorted(neighbors[center])]
    origin = points[-1] if len(points) == 4 else positions[center]
    return float(np.linalg.det(np.asarray(points[:3]) - origin))


def _align(template: ResidueGeometry, observed: dict[str, np.ndarray], fragment: set[str]) -> tuple:
    anchors = set()
    near_observation = set().union(*list(_shells(template.neighbors, set(observed)))[:3])
    if not fragment <= near_observation:
        raise ValueError("missing atom lies more than two bonds from any observed atom")
    for depth, shell in enumerate(_shells(template.neighbors, fragment)):
        if depth > 4:
            break
        anchors.update(shell & observed.keys())
        if len(anchors) < 3:
            continue
        ordered = sorted(anchors)
        ideal = np.array([template.coordinates[name] for name in ordered])
        actual = np.array([observed[name] for name in ordered])
        shift_ideal, shift_actual = ideal.mean(axis=0), actual.mean(axis=0)
        x, y = ideal - shift_ideal, actual - shift_actual
        if min(np.linalg.matrix_rank(x, tol=0.2), np.linalg.matrix_rank(y, tol=0.2)) < 2:
            continue
        left, _, right = np.linalg.svd(x.T @ y)
        left[:, -1] *= 1 if np.linalg.det(left @ right) > 0 else -1
        rotation = left @ right
        error = np.linalg.norm(x @ rotation - y, axis=1)
        rms = float(np.sqrt(np.mean(error ** 2)))
        if rms > 0.25 or error.max() > 0.40:
            raise ValueError(f"observed local geometry differs from the ideal anchors (RMS {rms:.2f} Å)")
        generated = {name: (template.coordinates[name] - shift_ideal) @ rotation + shift_actual
                     for name in sorted(fragment)}
        return generated, ordered, rms
    raise ValueError("fewer than three noncollinear local observed anchors")


def _check_fragment(template: ResidueGeometry, observed: dict, generated: dict) -> None:
    combined = {**observed, **generated}
    for name in generated:
        for other in template.neighbors[name] & combined.keys():
            actual = np.linalg.norm(combined[name] - combined[other])
            expected = np.linalg.norm(template.coordinates[name] - template.coordinates[other])
            if abs(actual - expected) > 0.25:
                raise ValueError(f"rebuilt bond {name}–{other} differs from the CCD by more than 0.25 Å")
    for center in template.chiral_centers:
        local = {center, *template.neighbors[center]}
        if not local <= combined.keys():
            if local & generated.keys():
                raise ValueError(f"remaining missing atoms leave the chirality at {center} unresolved")
            continue
        expected = _signed_volume(center, template.neighbors, template.coordinates)
        actual = _signed_volume(center, template.neighbors, combined)
        if abs(actual) < 0.15 or actual * expected <= 0:
            raise ValueError(f"candidate residue coordinates conflict with the CCD chirality at {center}")


def reconstruct_fragments(template: ResidueGeometry, observed: dict, protected: set[str]) -> list[dict]:
    """Propose or diagnose independent missing fragments from observed atoms only."""
    missing = set(template.elements) - observed.keys()
    results = []
    while missing:
        fragment = set().union(*_shells({name: template.neighbors[name] & missing for name in missing}, {min(missing)}))
        missing -= fragment
        result = {"atoms": sorted(fragment)}
        if fragment & protected:
            result.update(reason="deposited_link_endpoint_unobserved", protected_atoms=sorted(fragment & protected))
        else:
            try:
                _check_fragment(template, observed, {})
                result["positions"], result["anchors"], result["anchor_rmsd_angstrom"] = _align(template, observed, fragment)
                _check_fragment(template, observed, result["positions"])
            except ValueError as exc:
                result.pop("positions", None)
                result.update(reason="insufficient_local_geometry", detail=str(exc))
        results.append(result)
    return results


def _pdb_unobserved_ncaa(remarks, model_number):
    output = []
    in_model_range = True
    for line in remarks:
        if not line.startswith("REMARK 465"):
            continue
        text = line[10:].strip()
        if text.startswith("MODELS "):
            first, _, last = text.removeprefix("MODELS ").partition("-")
            if first.isdecimal() and last.isdecimal():
                in_model_range = int(first) <= model_number <= int(last)
            continue
        model, code, chain = line[11:14].strip(), line[15:18].strip(), line[19:20].strip()
        sequence, insertion = line[21:26].strip(), line[26:27].strip()
        if code in REPAIRABLE_NCAA and sequence.lstrip("-").isdecimal() and (
            (not model and in_model_range) or (model.isdecimal() and int(model) == model_number)
        ):
            output.append({"code": "unobserved_modified_residue", "resname": code, "chain": chain,
                           "residue": sequence + insertion, "method": "deposited PDB REMARK 465"})
    return output


def unobserved_ncaa(source: Path, model_number: int, pdb_remarks=()) -> list[dict]:
    """Report explicitly unobserved whole residues with supported CCD codes."""
    if not source.name.lower().endswith(_CIF_SUFFIXES):
        return _pdb_unobserved_ncaa(pdb_remarks, model_number)
    output = []
    for block in gemmi.cif.read(str(source)):
        for row in _rows(block, "_pdbx_unobs_or_zero_occ_residues."):
            code = _value(row, "auth_comp_id", _value(row, "label_comp_id"))
            if code not in REPAIRABLE_NCAA or _value(row, "PDB_model_num", str(model_number)) != str(model_number):
                continue
            sequence = _value(row, "auth_seq_id", _value(row, "label_seq_id"))
            output.append({
                "code": "unobserved_modified_residue", "resname": code,
                "chain": _value(row, "auth_asym_id", _value(row, "label_asym_id")),
                "residue": sequence + _value(row, "PDB_ins_code"),
                "method": "deposited mmCIF unobserved or zero-occupancy residue record",
            })
    return output
