"""ORCA-specific ESP and relaxed-scan data used by parameter fitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np
from opi.input.structures.structure import Structure
from rdkit import Chem
from scipy.constants import physical_constants

from .qm_identity import esp_identity


BOHR_ANGSTROM = physical_constants["Bohr radius"][0] * 1.0e10
ESP_SCALES = (1.4, 1.6, 1.8, 2.0)
CMAP_ANGLE_TOLERANCE_DEGREES = 0.5


@dataclass(frozen=True)
class DihedralScan:
    atoms: tuple[int, int, int, int]
    angles_degrees: tuple[float, ...]

    def validate(self, atom_count: int) -> None:
        if len(self.atoms) != 4 or len(set(self.atoms)) != 4 or any(
            not isinstance(index, int) or not 0 <= index < atom_count for index in self.atoms
        ):
            raise ValueError("a dihedral scan needs four distinct zero-based indices in the QM geometry")
        angles = np.asarray(self.angles_degrees, dtype=float)
        if len(angles) < 2 or not np.isfinite(angles).all() or np.any(np.abs(angles) > 360):
            raise ValueError("a dihedral scan needs at least two finite angles within [-360, 360] degrees")
        if len(np.unique(np.round(angles % 360, 8))) != len(angles):
            raise ValueError("dihedral scan angles must be distinct modulo 360 degrees")

    def orca_block(self) -> str:
        indices = " ".join(map(str, self.atoms))
        angles = " ".join(f"{angle:.8f}" for angle in self.angles_degrees)
        return f"%geom\n  Scan\n    D {indices} [{angles}]\n  end\nend\n"


@dataclass(frozen=True)
class CmapScan:
    """Two adjacent backbone dihedrals on a complete uniform periodic grid."""

    torsions: tuple[tuple[int, int, int, int], tuple[int, int, int, int]]
    phi_degrees: tuple[float, ...]
    psi_degrees: tuple[float, ...]

    def validate(self, atom_count: int) -> None:
        if len(self.torsions) != 2:
            raise ValueError("a backbone CMAP requires one phi and one psi torsion")
        phi, psi = self.torsions
        if phi[1:] != psi[:3] or len(set(phi) | set(psi)) != 5:
            raise ValueError("backbone phi and psi must be adjacent torsions on a five-atom path")
        if len(self.phi_degrees) != len(self.psi_degrees) or len(self.phi_degrees) < 4:
            raise ValueError("a backbone CMAP needs at least four angles per axis on a square grid")
        for atoms, angles in zip(self.torsions, (self.phi_degrees, self.psi_degrees), strict=True):
            DihedralScan(atoms, angles).validate(atom_count)
            wrapped = np.sort(np.asarray(angles) % 360)
            expected = np.arange(len(angles)) * (360 / len(angles))
            if not np.allclose(wrapped, expected, rtol=0, atol=1e-6):
                raise ValueError("backbone CMAP angles must uniformly tile the periodic circle from zero degrees")

    def orca_block(self) -> str:
        scans = []
        for atoms, angles in zip(self.torsions, (self.phi_degrees, self.psi_degrees), strict=True):
            indices = " ".join(map(str, atoms))
            values = " ".join(f"{angle:.8f}" for angle in angles)
            scans.append(f"    D {indices} [{values}]")
        return "%geom\n  MaxIter 250\n  Scan\n" + "\n".join(scans) + "\n  end\nend\n"


@dataclass(frozen=True)
class CmapPoint:
    """One constrained phi/psi optimization used to repair a damaged grid cell."""

    torsions: tuple[tuple[int, int, int, int], tuple[int, int, int, int]]
    angles_degrees: tuple[float, float]

    def validate(self, atom_count: int) -> None:
        if len(self.torsions) != 2 or len(self.angles_degrees) != 2:
            raise ValueError("a constrained CMAP point needs two torsions and angles")
        ring = (0.0, 90.0, 180.0, 270.0)
        CmapScan(self.torsions, ring, ring).validate(atom_count)
        if not np.isfinite(self.angles_degrees).all() or any(abs(x) > 360 for x in self.angles_degrees):
            raise ValueError("constrained phi and psi must be finite angles in [-360, 360]")

    def orca_block(self) -> str:
        constraints = []
        for atoms, angle in zip(self.torsions, self.angles_degrees, strict=True):
            indices = " ".join(map(str, atoms))
            constraints.append(f"    {{ D {indices} {angle:.8f} C }}")
        return "%geom\n  MaxIter 250\n  Constraints\n" + "\n".join(constraints) + "\n  end\nend\n"


def _sphere(samples: int) -> np.ndarray:
    index = np.arange(samples, dtype=float)
    z = 1.0 - 2.0 * (index + 0.5) / samples
    phase = np.pi * (3 - np.sqrt(5)) * index
    radial = np.sqrt(1 - z * z)
    return np.column_stack((radial * np.cos(phase), radial * np.sin(phase), z))


def build_esp_grid(geometry: Structure, samples_per_shell: int = 80) -> np.ndarray:
    """Sample exposed scaled van der Waals shells and return positions in Bohr."""
    if samples_per_shell < 1:
        raise ValueError("ESP shell sample count must be positive")
    coordinates = np.asarray([atom.get_coords_as_list() for atom in geometry.atoms])
    table = Chem.GetPeriodicTable()
    radii = np.asarray([table.GetRvdw(atom.element.value) for atom in geometry.atoms])
    if not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("an atom is missing a van der Waals radius for ESP grid generation")

    directions = _sphere(samples_per_shell)
    exposed = []
    for scale in ESP_SCALES:
        shell_radii_squared = (scale * radii) ** 2
        for center, radius in zip(coordinates, radii, strict=True):
            shell = center + scale * radius * directions
            displacement = shell[:, None, :] - coordinates
            distance_squared = np.einsum("...i,...i->...", displacement, displacement)
            outside = np.all(distance_squared >= shell_radii_squared * (1.0 - 1.0e-10), axis=1)
            exposed.append(shell[outside])
    points = np.concatenate(exposed) / BOHR_ANGSTROM
    if len(points) < len(coordinates):
        raise ValueError("the exposed ESP grid has too few points for this geometry")
    return points


def write_vpot_grid(path: Path, grid_bohr: np.ndarray) -> None:
    with path.open("w", encoding="ascii") as stream:
        stream.write(f"{len(grid_bohr)}\n")
        np.savetxt(stream, grid_bohr, fmt="%.12f")


def read_esp(
    path: Path, geometry: Structure, grid_bohr: np.ndarray, *, charge: int, multiplicity: int,
) -> dict[str, object]:
    with path.open(encoding="ascii") as stream:
        number_of_points = int(stream.readline())
        values = np.loadtxt(stream, ndmin=2)
    if number_of_points != len(grid_bohr) or values.shape != (number_of_points, 4):
        raise ValueError("ORCA ESP output does not match the requested grid size")
    if not np.isfinite(values).all() or not np.allclose(values[:, :3], grid_bohr, rtol=0, atol=1.0e-8):
        raise ValueError("ORCA ESP output contains invalid values or reordered grid points")
    return {
        "schema_version": 1,
        "source": "ORCA orca_vpot (SCF density; exposed RDKit van der Waals radius shells)",
        **esp_identity(
            [atom.element.value for atom in geometry.atoms],
            [atom.get_coords_as_list() for atom in geometry.atoms],
            charge, multiplicity,
        ),
        "grid_bohr": values[:, :3].tolist(),
        "potential_au": values[:, 3].tolist(),
    }


def _read_relaxed_scan(
    attempt: Path, expected_angles: np.ndarray, elements: list[str]
) -> tuple[np.ndarray, list]:
    values = np.loadtxt(attempt / "job.relaxscanact.dat", ndmin=2)
    target_count, axes = expected_angles.shape
    if values.shape != (target_count, axes + 1) or not np.isfinite(values).all():
        raise ValueError("ORCA relaxed scan did not yield one finite energy per requested grid point")
    angle_errors = (values[:, :axes] - expected_angles + 180) % 360 - 180
    if not np.allclose(angle_errors, 0, rtol=0, atol=1.0e-5):
        raise ValueError("ORCA relaxed scan angles differ from the requested angle sequence")

    with (attempt / "job.out").open(encoding="utf-8", errors="replace") as log:
        converged = sum("THE OPTIMIZATION HAS CONVERGED" in line for line in log)
    if converged != target_count:
        raise RuntimeError(f"only {converged} of {target_count} relaxed ORCA scan points converged")
    with (attempt / "job.allxyz").open(encoding="ascii") as stream:
        trajectory = "".join(line for line in stream if line.strip() != ">")
    frames = list(Structure.from_trj_xyz_block(trajectory))
    if len(frames) != target_count:
        raise ValueError("ORCA relaxed scan trajectory does not match the energy profile")
    coordinates = []
    for frame in frames:
        if [atom.element.value for atom in frame.atoms] != elements:
            raise ValueError("ORCA relaxed scan changed the QM atom order")
        coordinates.append([atom.get_coords_as_list() for atom in frame.atoms])
    if not np.isfinite(coordinates).all():
        raise ValueError("ORCA relaxed scan contains nonfinite Cartesian coordinates")
    return values, coordinates


def read_dihedral_scan(
    attempt: Path, scan: DihedralScan, elements: list[str]
) -> dict[str, object]:
    values, coordinates = _read_relaxed_scan(attempt, np.asarray(scan.angles_degrees)[:, None], elements)
    return {
        "schema_version": 1,
        "source": "ORCA relaxed scan (final single-point energies and optimized per-angle geometries)",
        "atoms": list(scan.atoms),
        "angles_degrees": values[:, 0].tolist(),
        "qm_energies_hartree": values[:, 1].tolist(),
        "geometries_angstrom": coordinates,
    }


def cmap_angle_errors(coordinates, torsions, expected) -> np.ndarray:
    """Return each geometry's angular error using the shortest periodic difference."""
    observed = np.degrees([
        [gemmi.calculate_dihedral(*(gemmi.Position(*frame[index]) for index in axis)) for axis in torsions]
        for frame in coordinates
    ])
    errors = np.abs((observed - expected + 180) % 360 - 180)
    frame_points = np.asarray(coordinates)[:, np.asarray(torsions), :]
    bonds = np.diff(frame_points, axis=2)
    normals = np.cross(bonds[:, :, :-1], bonds[:, :, 1:])
    has_defined_planes = (np.linalg.norm(normals, axis=-1) > 1e-10).all(axis=-1)
    return np.where(np.isfinite(errors) & has_defined_planes, errors, np.inf)


def read_cmap_scan(attempt: Path, scan: CmapScan, elements: list[str]) -> dict:
    """Verify the geometry and energy at each point of an ORCA nested phi/psi scan."""
    grid = np.stack(np.meshgrid(scan.phi_degrees, scan.psi_degrees, indexing="ij"), axis=-1)
    values, coordinates = _read_relaxed_scan(attempt, grid.reshape(-1, 2), elements)
    max_delta = float(cmap_angle_errors(coordinates, scan.torsions, values[:, :2]).max())
    if max_delta > CMAP_ANGLE_TOLERANCE_DEGREES:
        raise ValueError(f"ORCA CMAP coordinates do not reproduce their declared phi/psi angles ({max_delta:g} degrees)")
    return {
        "schema_version": 1,
        "source": "ORCA coupled relaxed backbone phi/psi scan",
        "elements": elements,
        "torsions": [list(atoms) for atoms in scan.torsions],
        "phi_degrees": list(scan.phi_degrees),
        "psi_degrees": list(scan.psi_degrees),
        "qm_energies_hartree": values[:, 2].reshape(grid.shape[:2]).tolist(),
        "geometries_angstrom": coordinates,
        "max_angle_error_degrees": max_delta,
    }
