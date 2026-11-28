"""Read ORCA Cartesian Hessians and project modified Seminario terms."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from .common import BOHR_TO_ANGSTROM, HARTREE_TO_KCAL_MOL, indices, sequence

_METHOD = "modified Seminario (Allen, Payne and Cole, 2018)"
_COLLINEAR_TOLERANCE = 1.0e-7
_FREQUENCY_ROUNDING_CM1 = 1.0e-4


@dataclass(frozen=True)
class OrcaHessian:
    """Unweighted Cartesian force derivatives and optimized ORCA geometry."""

    elements: tuple[str, ...]
    positions_angstrom: np.ndarray
    matrix_hartree_bohr2: np.ndarray
    frequencies_cm1: tuple[float, ...]

    def vibrational_summary(self) -> dict[str, Any]:
        """Classify physical modes after ORCA's projection of rigid translations and rotations."""
        centered = self.positions_angstrom - self.positions_angstrom.mean(axis=0)
        rigid_modes = 5 if np.linalg.matrix_rank(centered, tol=1.0e-5) <= 1 else 6
        expected = 3 * len(self.elements) - rigid_modes
        modes = [
            (index, value) for index, value in enumerate(self.frequencies_cm1)
            if abs(value) > _FREQUENCY_ROUNDING_CM1
        ]
        imaginary = [{"index": index, "frequency_cm1": value} for index, value in modes if value < 0]
        lowest = min((value for _, value in modes), default=None)
        if imaginary:
            status = "imaginary_modes"
        elif expected > 0 and len(modes) >= expected:
            status = "minimum"
        else:
            status = "incomplete" if not self.frequencies_cm1 else "unresolved_zero_modes"
        return {
            "status": status, "lowest_frequency_cm1": lowest, "imaginary_modes": imaginary,
            "vibrations_observed": len(modes), "vibrations_expected": max(expected, 0),
            "zero_tolerance_cm1": _FREQUENCY_ROUNDING_CM1,
        }


def _read_sections(
    path: Path, wanted: tuple[str, ...] = ("$atoms", "$hessian", "$vibrational_frequencies"),
) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    records = None
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith("$"):
                section = line.split()[0].lower()
                records = None
                if section in wanted:
                    if section in sections:
                        raise ValueError(f"duplicate {section} block")
                    records = sections[section] = []
            elif records is not None and line and not line.startswith("#"):
                records.append(line)
    return sections


def _orca_float(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


def _read_matrix(records: list[str], dimension: int) -> np.ndarray:
    if int(records[0]) != dimension:
        raise ValueError("Hessian dimension does not match the atom count")
    matrix = np.empty((dimension, dimension))
    record = 1
    first = 0
    while first < dimension:
        columns = [int(value) for value in records[record].split()]
        last = first + len(columns)
        if not columns or last > dimension or columns != list(range(first, last)):
            raise ValueError("unexpected Hessian column block")
        record += 1
        for row in range(dimension):
            fields = records[record].split()
            if len(fields) != len(columns) + 1 or int(fields[0]) != row:
                raise ValueError("missing or malformed Hessian row")
            matrix[row, first:last] = [_orca_float(field) for field in fields[1:]]
            record += 1
        first = last
    if record != len(records):
        raise ValueError("unexpected records at end of Hessian block")
    return matrix


def read_orca_hessian(path: str | Path) -> OrcaHessian:
    """Read the full Cartesian Hessian and atom order from a native ORCA .hess file."""
    path = Path(path)
    try:
        sections = _read_sections(path)
        atoms = sections["$atoms"]
        count = int(atoms[0])
        atom_records = [line.split() for line in atoms[1:]]
        if count <= 0 or len(atom_records) != count or any(len(row) != 5 for row in atom_records):
            raise ValueError("malformed ORCA atom block")
        elements = tuple(row[0].capitalize() for row in atom_records)
        positions = np.array([[_orca_float(x) for x in row[2:]] for row in atom_records])
        matrix = _read_matrix(sections["$hessian"], 3 * count)
        frequency_records = sections.get("$vibrational_frequencies")
        frequencies = ()
        if frequency_records is not None:
            modes = [line.split() for line in frequency_records[1:]]
            if len(modes) != int(frequency_records[0]) or len(modes) != 3 * count:
                raise ValueError("vibrational frequency block does not match the atom count")
            frequencies = tuple(
                _orca_float(mode[1]) for mode in modes if len(mode) == 2
            )
            if len(frequencies) != len(modes) or any(int(mode[0]) != i for i, mode in enumerate(modes)):
                raise ValueError("malformed ORCA vibrational frequency block")
        if not all(np.all(np.isfinite(item)) for item in (positions, matrix, frequencies)):
            raise ValueError("Hessian data contain non-finite values")
        if not np.allclose(matrix, matrix.T, rtol=1.0e-6, atol=1.0e-7):
            raise ValueError("Cartesian Hessian is not symmetric")
    except (KeyError, IndexError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid ORCA Hessian {path}: {exc}") from exc
    return OrcaHessian(elements, positions * BOHR_TO_ANGSTROM, (matrix + matrix.T) / 2, frequencies)


def read_orca_normal_mode(path: Path, atom_count: int, index: int) -> np.ndarray:
    """Return one ORCA normal-mode column as Cartesian displacement vectors."""
    dimension = 3 * atom_count
    try:
        shape, *records = _read_sections(path, ("$normal_modes",))["$normal_modes"]
        if list(map(int, shape.split())) != [dimension, dimension] or not 0 <= index < dimension:
            raise ValueError("normal-mode dimensions or index do not match the Hessian")
        mode = _read_matrix([str(dimension), *records], dimension)[:, index].reshape(atom_count, 3)
        if not np.isfinite(mode).all() or not np.any(mode):
            raise ValueError("normal-mode displacement is empty or nonfinite")
        return mode
    except (KeyError, IndexError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid ORCA normal mode {index} in {path}: {exc}") from exc


def bond_graph(cluster: Mapping[str, Any], atom_count: int) -> tuple[set[tuple[int, int]], list[set[int]]]:
    """Build the cluster bond graph, including explicitly modeled coordination edges."""
    bonds: set[tuple[int, int]] = set()
    neighbors: list[set[int]] = [set() for _ in range(atom_count)]
    for entry in sequence(cluster.get("bonds", []), "cluster bonds"):
        if not isinstance(entry, Mapping):
            raise ValueError("cluster bonds must be objects")
        first, second = indices(entry.get("atoms"), 2, atom_count, "cluster bond")
        bonds.add(tuple(sorted((first, second))))
        neighbors[first].add(second)
        neighbors[second].add(first)
    return bonds, neighbors


def _targets(
    candidates: set[tuple[int, ...]],
    target_spec: Mapping[str, Any],
    label: str,
    length: int,
    count: int,
) -> list[tuple[int, ...]]:
    if label not in target_spec:
        return sorted(candidates)
    targets = {
        min(term, term[::-1])
        for item in sequence(target_spec[label], f"fit_targets.{label}")
        for term in (indices(item, length, count, f"fit_targets.{label}"),)
    }
    if extra := targets - candidates:
        raise ValueError(f"fit_targets.{label} contains terms outside the cluster bond graph: {sorted(extra)}")
    return sorted(targets)


def _tangent(direction: np.ndarray, other: np.ndarray) -> np.ndarray | None:
    in_plane = other - np.dot(direction, other) * direction
    length = np.linalg.norm(in_plane)
    return None if length < _COLLINEAR_TOLERANCE else in_plane / length


def _transverse_directions(axis: np.ndarray) -> np.ndarray:
    perpendicular = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    perpendicular /= np.linalg.norm(perpendicular)
    second = np.cross(axis, perpendicular)
    angles = np.arange(36) * (np.pi / 36)
    return np.cos(angles[:, None]) * perpendicular + np.sin(angles[:, None]) * second


def _projection(spectra: tuple, directions: np.ndarray) -> np.ndarray:
    """Average the two directed 3x3 off-diagonal block projections."""
    forward, reverse = spectra
    projected = (
        np.abs(directions @ forward[1]) @ forward[0]
        + np.abs(directions @ reverse[1]) @ reverse[0]
    ) / 2
    return np.real_if_close(projected, tol=1000)


def _angle_branch(
    directions: np.ndarray,
    other_atom: int,
    arm: tuple[int, int],
    vectors: dict,
    neighbors: list[set[int]],
    lengths: dict,
    eigen: dict,
) -> np.ndarray:
    center, terminal = arm
    tangents = [
        tangent
        for neighbor in sorted(neighbors[center] - {terminal, other_atom})
        if (tangent := _tangent(vectors[arm], vectors[center, neighbor])) is not None
    ]
    scale = 1.0
    if tangents:
        scale += np.mean((directions @ np.array(tangents).T) ** 2, axis=-1)
    return lengths[arm] ** 2 * _projection(eigen[tuple(sorted(arm))], directions) / scale


def fit_bonded(
    cluster: Mapping[str, Any],
    hessian: OrcaHessian,
    expected_elements: tuple[str, ...],
) -> tuple[list[dict], list[dict], dict]:
    """Project bond and angle curvatures in the E = 1/2 k (x - x0)^2 convention."""
    if hessian.elements != expected_elements:
        raise ValueError("ORCA Hessian atom count or element order differs from the QM cluster")
    count = len(expected_elements)
    edges, neighbors = bond_graph(cluster, count)
    angles = {
        (first, center, second)
        for center, adjacent in enumerate(neighbors)
        for first, second in combinations(sorted(adjacent), 2)
    }
    target_spec = cluster.get("fit_targets", {})
    if not isinstance(target_spec, Mapping):
        raise ValueError("cluster fit_targets must be an object")
    bond_targets = _targets(edges, target_spec, "bonds", 2, count)
    angle_targets = _targets(angles, target_spec, "angles", 3, count)

    h = hessian.matrix_hartree_bohr2 * HARTREE_TO_KCAL_MOL / BOHR_TO_ANGSTROM**2
    positions = hessian.positions_angstrom
    eigen, vectors, lengths = {}, {}, {}
    for first, second in sorted(edges):
        a = slice(3 * first, 3 * first + 3)
        b = slice(3 * second, 3 * second + 3)
        eigen[first, second] = (np.linalg.eig(-h[a, b]), np.linalg.eig(-h[b, a]))
        vector = positions[second] - positions[first]
        length = float(np.linalg.norm(vector))
        if length < 1.0e-8:
            raise ValueError(f"coincident Hessian atoms in cluster bond {(first, second)}")
        lengths[first, second] = lengths[second, first] = length
        vectors[first, second], vectors[second, first] = vector / length, -vector / length

    bond_terms, angle_terms, warnings = [], [], []
    for pair in bond_targets:
        force = _projection(eigen[pair], vectors[pair])
        if np.iscomplexobj(force) or not np.isfinite(force) or force <= 0:
            warnings.append(f"Bond {list(pair)} has a nonpositive or nonreal projected curvature.")
            continue
        bond_terms.append({
            "atoms": list(pair),
            "length_angstrom": lengths[pair],
            "k_kcal_mol_angstrom2": float(force),
            "source": _METHOD,
        })

    for a, center, c in angle_targets:
        arm_a, arm_c = (center, a), (center, c)
        direction_a, direction_c = vectors[arm_a], vectors[arm_c]
        theta = float(np.degrees(np.arccos(np.clip(np.dot(direction_a, direction_c), -1.0, 1.0))))
        pa = _tangent(direction_a, direction_c)
        if pa is None:
            if theta < 90:
                warnings.append(f"Angle {[a, center, c]} has overlapping arms.")
                continue
            pa = pc = _transverse_directions(direction_a)
            warnings.append(f"Angle {[a, center, c]} uses an averaged curvature for linear geometry.")
        else:
            pc = np.cross(direction_c, np.cross(direction_a, pa))

        ka = _angle_branch(pa, c, arm_a, vectors, neighbors, lengths, eigen)
        kc = _angle_branch(pc, a, arm_c, vectors, neighbors, lengths, eigen)
        if any(np.iscomplexobj(k) or not np.all(np.isfinite(k)) or np.any(k <= 0) for k in (ka, kc)):
            warnings.append(f"Angle {[a, center, c]} has a nonpositive or nonreal projected curvature.")
            continue
        force = float(np.mean(ka * kc / (ka + kc)))
        angle_terms.append({
            "atoms": [a, center, c],
            "angle_degrees": theta,
            "k_kcal_mol_rad2": force,
            "source": _METHOD,
        })

    imaginary = [value for value in hessian.frequencies_cm1 if value < -20.0]
    if imaginary:
        warnings.append("The QM Hessian has imaginary modes below −20 cm⁻¹.")
    diagnostics = {
        "method": _METHOD,
        "requested_bonds": len(bond_targets),
        "requested_angles": len(angle_targets),
        "imaginary_frequencies_cm-1": imaginary,
        "warnings": warnings,
    }
    return bond_terms, angle_terms, diagnostics
