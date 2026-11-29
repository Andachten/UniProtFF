"""Plan mapped backbone CMAP scans and match their quantum poses to an MM parent."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import gemmi
import numpy as np

from .cluster_identity import cluster_binding
from .qm_artifacts import CMAP_ANGLE_TOLERANCE_DEGREES, CmapPoint, CmapScan, cmap_angle_errors
from .storage import fingerprint

if TYPE_CHECKING:
    from .structures import Atom
    from .topology import TopologyIR


def cmap_targets(cluster: dict, requested_points: int | None) -> tuple[int, list, str]:
    """Default to 30-degree spacing for mapped nonstandard peptide backbones."""
    targets = cluster.get("fit_targets", {}).get("cmap", [])
    if not targets:
        return 0, [], "no mapped backbone phi/psi pair"
    if requested_points == 0:
        return 0, [], "disabled in the quantum options"
    if requested_points is None:
        residue = gemmi.find_tabulated_residue(cluster.get("residue", {}).get("resname", ""))
        if residue.is_amino_acid() and residue.is_standard():
            return 0, [], "standard residue uses its parent backbone parameterization"
    return requested_points or 12, targets, "mapped backbone phi/psi"


def prepare_cmap_scan(cluster: dict, target: dict, atoms: list[Atom], points: int) -> CmapScan:
    torsions = (tuple(target["phi"]), tuple(target["psi"]))
    axis = tuple(float(index * (360 / points)) for index in range(points))
    specification = CmapScan(torsions, axis, axis)
    specification.validate(len(atoms))
    edges = {tuple(sorted(bond["atoms"])) for bond in cluster["bonds"] if bond["kind"] == "covalent"}
    if any(tuple(sorted(pair)) not in edges for torsion in torsions for pair in zip(torsion, torsion[1:])):
        raise ValueError("backbone phi/psi indices must follow covalent bonds in the QM cluster")

    axes = []
    for torsion in torsions:
        points_xyz = [gemmi.Position(*atoms[index].position_angstrom) for index in torsion]
        observed = float(np.degrees(gemmi.calculate_dihedral(*points_xyz)))
        if not np.isfinite(observed):
            raise ValueError("the minimized QM cluster has a degenerate backbone dihedral")
        start = min(range(len(axis)), key=lambda index: abs((axis[index] - observed + 180) % 360 - 180))
        axes.append(axis[start:] + axis[:start])
    return CmapScan(torsions, *axes)


class CmapGeometryError(ValueError):
    """At least one grid cell has inconsistent covalent geometry or angles."""

    def __init__(self, report: dict):
        self.report = report
        rejected = [
            f"({point['phi_degrees']:g}, {point['psi_degrees']:g})"
            for point in report["uncovered_points"]
        ]
        super().__init__(f"CMAP geometry integrity failed at phi/psi in degrees {', '.join(rejected)}")


def cmap_geometry_quality(cluster: dict, surface: dict) -> dict:
    """Check the mapped local chemistry even when ORCA reports optimizer convergence."""
    phi, psi = (np.asarray(surface[axis], dtype=float) for axis in ("phi_degrees", "psi_degrees"))
    if any(axis.ndim != 1 or not axis.size or not np.isfinite(axis).all() for axis in (phi, psi)):
        raise ValueError("CMAP geometry needs nonempty, finite angle labels")
    coords = np.asarray(surface["geometries_angstrom"], dtype=float)
    atom_count = len(cluster["atoms"])
    torsions = tuple(tuple(axis) for axis in surface["torsions"])
    CmapPoint(torsions, (0., 0.)).validate(atom_count)
    if coords.shape != (len(phi) * len(psi), atom_count, 3) or not np.isfinite(coords).all():
        raise ValueError("CMAP coordinates must cover the finite Cartesian grid in the mapped atom order")
    reference = np.asarray(
        surface.get("reference_geometry_angstrom", [atom["position_angstrom"] for atom in cluster["atoms"]]),
        dtype=float,
    )
    if reference.shape != (atom_count, 3) or not np.isfinite(reference).all():
        raise ValueError("CMAP reference geometry must have one finite Cartesian vector per mapped atom")
    edges = np.asarray([
        bond["atoms"] for bond in cluster["bonds"] if bond.get("kind", "covalent") == "covalent"
    ], dtype=int)
    if not len(edges):
        raise ValueError("CMAP geometry integrity requires a mapped covalent graph")
    first, second = edges.T
    distances = np.linalg.norm(coords[:, first] - coords[:, second], axis=-1)
    reference_distances = np.linalg.norm(reference[first] - reference[second], axis=-1)
    if np.any(reference_distances < 0.4):
        raise ValueError("CMAP reference geometry contains a degenerate covalent bond")
    delta = np.abs(distances - reference_distances)
    tolerance = np.maximum(0.35, 0.35 * reference_distances)
    failures: dict[int, list] = {}
    for point, edge in np.argwhere(delta > tolerance):
        failures.setdefault(int(point), []).append({
            "kind": "covalent_bond_length_change",
            "atoms": edges[edge].tolist(),
            "reference_angstrom": float(reference_distances[edge]),
            "observed_angstrom": float(distances[point, edge]),
        })

    _, nitrogen, alpha, carbonyl = torsions[0]
    neighbors = {int(second[e]) for e in np.flatnonzero(first == alpha)}
    neighbors.update(int(first[e]) for e in np.flatnonzero(second == alpha))
    substituents = neighbors - {nitrogen, carbonyl}
    elements = [atom["element"] for atom in cluster["atoms"]]
    if len(substituents) == 2 and sorted(elements[index] == "H" for index in substituents) == [False, True]:
        heavy = next(index for index in substituents if elements[index] != "H")
        axes = [nitrogen, carbonyl, heavy]
        volume = np.linalg.det(reference[axes] - reference[alpha])
        volumes = np.linalg.det(coords[:, axes] - coords[:, alpha:alpha + 1])
        if abs(volume) < 0.1:
            raise ValueError("CMAP reference geometry has a degenerate chiral alpha carbon")
        for point in np.flatnonzero(volume * volumes <= 0):
            failures.setdefault(int(point), []).append({"kind": "changed_backbone_stereochemistry", "atom": alpha})
    expected = np.stack(np.meshgrid(phi, psi, indexing="ij"), axis=-1).reshape(-1, 2)
    errors = cmap_angle_errors(coords, torsions, expected)
    for point, axis in np.argwhere(errors > CMAP_ANGLE_TOLERANCE_DEGREES):
        error = errors[point, axis]
        failures.setdefault(int(point), []).append({
            "kind": "dihedral_angle_mismatch",
            "axis": ("phi", "psi")[axis],
            "periodic_error_degrees": float(error) if np.isfinite(error) else None,
        })
    maximum_angle_error = errors.max()
    uncovered = [
        {
            "point_index": index, "phi_degrees": float(phi[index // len(psi)]), "psi_degrees": float(psi[index % len(psi)]),
            "issues": issues,
        }
        for index, issues in sorted(failures.items())
    ]
    return {
        "status": "accepted" if not uncovered else "incomplete_chemical_coverage",
        "grid_points": len(coords),
        "verified_points": len(coords) - len(uncovered),
        "uncovered_points": uncovered,
        "max_angle_error_degrees": float(maximum_angle_error) if np.isfinite(maximum_angle_error) else None,
        "angle_tolerance_degrees": CMAP_ANGLE_TOLERANCE_DEGREES,
        "max_bond_length_change_angstrom": float(delta.max()),
        "bond_length_tolerance": {"absolute_floor_angstrom": 0.35, "relative_to_reference": 0.35},
    }


def cmap_baseline_sha256(cluster: dict, surface: dict) -> str:
    fields = ("torsions", "phi_degrees", "psi_degrees", "geometries_angstrom", "mm_energies_kcal_mol")
    if any(field not in surface for field in fields):
        raise ValueError("a bound CMAP baseline needs ordered grid coordinates and energies")
    return fingerprint({
        "cluster_binding": cluster_binding(cluster),
        "forcefield": surface.get("baseline_forcefield"),
        "water_model": surface.get("baseline_water_model"),
        **{field: np.asarray(surface[field], dtype=float).tolist() for field in fields},
    })


def cmap_repair_seeds(
    cluster: dict, surface: dict, point: dict, valid_indices: list[int],
) -> list[tuple[int, list, CmapPoint]]:
    """Use nearby valid frames to seed independent constrained optimizations."""
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms

    molecule = Chem.RWMol()
    for atom in cluster["atoms"]:
        molecule.AddAtom(Chem.Atom(atom["element"]))
    for bond in cluster["bonds"]:
        if bond.get("kind", "covalent") == "covalent":
            molecule.AddBond(*bond["atoms"], Chem.BondType.SINGLE)
    Chem.GetSymmSSSR(molecule)
    torsions = tuple(tuple(axis) for axis in surface["torsions"])
    angles = (float(point["phi_degrees"]), float(point["psi_degrees"]))
    specification = CmapPoint(torsions, angles)
    phi, psi = surface["phi_degrees"], surface["psi_degrees"]

    def angular_distance(index: int) -> float:
        previous = (phi[index // len(psi)], psi[index % len(psi)])
        return sum(((source - target + 180) % 360 - 180) ** 2 for source, target in zip(previous, angles))

    seeds = []
    for index in sorted(valid_indices, key=angular_distance)[:3]:
        frame = surface["geometries_angstrom"][index]
        conformer = Chem.Conformer(len(frame))
        for atom, xyz in enumerate(frame):
            conformer.SetAtomPosition(atom, xyz)
        molecule.RemoveAllConformers()
        molecule.AddConformer(conformer)
        pose = molecule.GetConformer()
        try:
            for axis, angle in zip(torsions, angles, strict=True):
                rdMolTransforms.SetDihedralDeg(pose, *axis, angle)
        except ValueError:
            # A ring-bond torsion still permits an unmodified nearby starting point.
            seeds.append((index, frame, specification))
        else:
            seeds.append((index, pose.GetPositions().tolist(), specification))
    return seeds


def match_cmap_surface(
    topology: TopologyIR,
    surface: dict,
    *,
    cluster: dict,
    platform_name: str = "CPU",
) -> dict:
    """Evaluate the parent on the verified QM grid with the target CMAP excluded."""
    import openmm as mm

    from ._topology_openmm import _patch_cmaps, pair
    from .quality import evaluate_mm_surface

    torsions = tuple(tuple(indices) for indices in surface["torsions"])
    specification = CmapScan(
        torsions, tuple(surface["phi_degrees"]), tuple(surface["psi_degrees"]),
    )
    specification.validate(len(cluster["atoms"]))
    integrity = cmap_geometry_quality(cluster, surface)
    if integrity["uncovered_points"]:
        raise CmapGeometryError(integrity)
    if any(index not in topology.cluster_atoms for torsion in torsions for index in torsion):
        raise ValueError("the CMAP baseline needs every scanned backbone atom mapped into the MM topology")
    system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(topology.system))
    bonds = {pair(first.index, second.index) for first, second in topology.topology.bonds()}

    def count_cmaps() -> int:
        return sum(
            force.getNumTorsions() for force in system.getForces()
            if isinstance(force, mm.CMAPTorsionForce)
        )

    term_count = count_cmaps()
    _patch_cmaps(
        system, [{
            "torsions": torsions, "angles_degrees": [0., 90., 180., 270.],
            "grid_kcal_mol": [[0.] * 4 for _ in range(4)],
        }], topology.cluster_atoms, bonds, set(),
    )
    removed = term_count + 1 - count_cmaps()
    energies = evaluate_mm_surface(
        replace(topology, system=system), surface, cluster=cluster, platform_name=platform_name,
    )
    shape = len(specification.phi_degrees), len(specification.psi_degrees)
    matched = {
        **surface,
        "mm_energies_kcal_mol": np.asarray(energies).reshape(shape).tolist(),
        "baseline_source": f"{topology.forcefield} matched QM poses with the target CMAP excluded",
        "removed_native_cmap_terms": removed,
        "geometry_quality": integrity,
        "max_angle_error_degrees": integrity["max_angle_error_degrees"],
        "baseline_forcefield": topology.forcefield,
        "baseline_water_model": topology.provenance["water_model"],
    }
    return {**matched, "baseline_sha256": cmap_baseline_sha256(cluster, matched)}
