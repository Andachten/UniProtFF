"""Physical quality checks and QM/MM scan comparisons using OpenMM."""

from __future__ import annotations

from itertools import combinations
from math import isfinite
from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

import gemmi
import numpy as np
import openmm as mm
from openmm import app, unit

from ._topology_openmm import KJ, KCAL_TO_KJ, canonical, pair
from .topology import ANGSTROM, TopologyIR, _bond_indices, _json_dump


HARTREE_TO_KCAL_MOL = 627.5094740631


def _context(system, integrator, platform_name: str):
    platform = mm.Platform.getPlatformByName(platform_name)
    properties = {}
    if platform.getName() == "CPU":
        try:
            threads = int(environ.get("OPENMM_CPU_THREADS", "1"))
        except ValueError:
            raise ValueError("OPENMM_CPU_THREADS must be a positive integer") from None
        if threads < 1:
            raise ValueError("OPENMM_CPU_THREADS must be a positive integer")
        properties["Threads"] = str(threads)
    return mm.Context(system, integrator, platform, properties)


def _align(geometry: np.ndarray, template: np.ndarray) -> np.ndarray:
    center = geometry.mean(axis=0)
    target = template.mean(axis=0)
    left, _, right = np.linalg.svd((geometry - center).T @ (template - target))
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    return (geometry - center) @ (left @ right) + target


def _scan_frames(topology: TopologyIR, scan: dict, cluster: dict | None):
    reference = topology.positions_angstrom
    frames = np.asarray(scan["geometries_angstrom"], dtype=float)
    if frames.ndim != 3 or frames.shape[-1] != 3 or not len(frames) or not np.isfinite(frames).all():
        raise ValueError("scan geometries must be a finite nonempty list of Cartesian atom positions")
    if cluster is None:
        if frames.shape[1:] != reference.shape:
            raise ValueError("whole-system scan geometries require the full assembled atom order")
        return frames
    if frames.shape[1] != len(cluster["atoms"]):
        raise ValueError("scan geometry atom count does not match the cluster")
    mapping = topology.cluster_atoms
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("the cluster scan mapping is not one-to-one")
    if any(index not in mapping and atom.get("role") != "cap" for index, atom in enumerate(cluster["atoms"])):
        raise ValueError("scan has unmapped non-cap atoms. Supply a typed standalone cluster or precomputed MM energies")
    if not mapping:
        raise ValueError("the assembled topology has no mapped scan atoms")
    local, global_ = zip(*sorted(mapping.items()))
    result = np.repeat(reference[None, ...], len(frames), axis=0)
    for output, frame in zip(result, frames):
        output[list(global_)] = _align(frame[list(local)], reference[list(global_)])
    return result


def evaluate_mm_surface(
    topology: TopologyIR,
    scan: dict,
    *,
    cluster: dict | None = None,
    exclude_fitted_torsion: bool = False,
    platform_name: str = "CPU",
) -> list[float]:
    """Evaluate matching QM poses in kcal/mol, optionally removing the target proper term."""
    frames = _scan_frames(topology, scan, cluster)
    system = topology.system
    if exclude_fitted_torsion:
        indices = tuple(scan["atoms"])
        if len(indices) != 4 or any(type(index) is not int for index in indices) or len(set(indices)) != 4:
            raise ValueError("MM baseline requires four distinct torsion indices")
        if cluster is not None:
            if any(index not in topology.cluster_atoms for index in indices):
                raise ValueError("MM baseline torsion has an unmapped atom")
            indices = tuple(topology.cluster_atoms[index] for index in indices)
        if any(index < 0 or index >= system.getNumParticles() for index in indices):
            raise ValueError("MM baseline torsion index is out of range")
        bonds = _bond_indices(topology.topology)
        if not all(pair(first, second) in bonds for first, second in zip(indices, indices[1:])):
            raise ValueError("MM baseline torsion is not an ordered covalent path")
        target = canonical(indices)
        system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
        for force in system.getForces():
            if isinstance(force, mm.PeriodicTorsionForce):
                for i in range(force.getNumTorsions()):
                    *atoms, n, phase, _ = force.getTorsionParameters(i)
                    if canonical(tuple(atoms)) == target:
                        force.setTorsionParameters(i, *atoms, n, phase, 0)
            elif isinstance(force, mm.RBTorsionForce):
                for i in range(force.getNumTorsions()):
                    atoms = force.getTorsionParameters(i)[:4]
                    if canonical(tuple(atoms)) == target:
                        force.setTorsionParameters(i, *atoms, *([0.0] * 6))

    integrator = mm.VerletIntegrator(0.001)
    context = _context(system, integrator, platform_name)
    try:
        energies = []
        for frame in frames:
            context.setPositions(frame * ANGSTROM)
            context.computeVirtualSites()
            energies.append(context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole))
    finally:
        del context, integrator
    if not np.isfinite(energies).all():
        raise ValueError("MM scan contains nonfinite energies")
    return energies


def compare_surfaces(quantum: Sequence[float], mechanics: Sequence[float]) -> dict:
    """Compare energy differences after removing each surface's arbitrary offset."""
    qm, mm_values = np.asarray(quantum, dtype=float), np.asarray(mechanics, dtype=float)
    if qm.shape != mm_values.shape or qm.ndim != 1 or len(qm) < 2 or not np.isfinite([qm, mm_values]).all():
        raise ValueError("QM and MM surfaces must contain the same two or more finite energy samples")
    qm = qm - qm.min()
    mm_values = mm_values - mm_values.min()
    correlation = float(np.corrcoef(qm, mm_values)[0, 1]) if np.ptp(qm) > 1e-10 and np.ptp(mm_values) > 1e-10 else None
    return {
        "samples": len(qm),
        "pearson_r": correlation,
        "relative_energy_rmse_kcal_mol": float(np.sqrt(np.mean((qm - mm_values)**2))),
        "relative_qm_energies_kcal_mol": qm.tolist(),
        "relative_mm_energies_kcal_mol": mm_values.tolist(),
    }


def _drift_metric(keys: list, values) -> dict:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"count": 0, "rms": None, "max": None, "worst": []}
    worst = np.argsort(-np.abs(values), kind="stable")[:5]
    return {
        "count": len(values), "rms": float(np.sqrt(np.mean(values**2))), "max": float(np.max(np.abs(values))),
        "worst": [{"atoms": list(keys[index]), "deviation": float(values[index])} for index in worst],
    }


def _angle(vectors1, vectors2):
    products = np.linalg.norm(vectors1, axis=-1) * np.linalg.norm(vectors2, axis=-1)
    if np.any(products < 1e-9):
        raise ValueError("geometry check encountered coincident atoms")
    return np.rad2deg(np.arccos(np.clip(np.sum(vectors1 * vectors2, axis=-1) / products, -1, 1)))


def _bond_values(coordinates, keys):
    indices = np.asarray(keys, dtype=int).reshape(-1, 2)
    return np.linalg.norm(coordinates[indices[:, 0]] - coordinates[indices[:, 1]], axis=1)


def _angle_values(coordinates, keys):
    indices = np.asarray(keys, dtype=int).reshape(-1, 3)
    return _angle(coordinates[indices[:, 0]] - coordinates[indices[:, 1]], coordinates[indices[:, 2]] - coordinates[indices[:, 1]])


def _input_angle_repairs(
    reference, before, after, targets, source_atoms, ambiguous, absolute_limit,
):
    """Accept only observed angles that move markedly closer to a unique target."""
    accepted, remaining, drifts = [], [], []
    for indices, start, finish in zip(reference, before, after, strict=True):
        target = targets[indices]
        start_error, finish_error = abs(start - target), abs(finish - target)
        if (
            indices not in ambiguous and all(index in source_atoms for index in indices)
            and start_error > absolute_limit and finish_error <= absolute_limit and finish_error <= 0.5 * start_error
        ):
            accepted.append({
                "atoms": list(indices), "source_atoms": [source_atoms[index] for index in indices],
                "input_degrees": float(start), "target_degrees": target, "final_degrees": float(finish),
                "input_error_degrees": float(start_error), "final_error_degrees": float(finish_error),
            })
        else:
            remaining.append(indices)
            drifts.append(finish - start)
    return {
        "absolute_limit_degrees": absolute_limit, "maximum_retained_error_fraction": 0.5,
        "accepted": accepted, "remaining_angle_drift_degrees": _drift_metric(remaining, drifts),
    }


def _geometry_checks(topology, before, after, *, angle_repair_limit_degrees=None):
    system = topology.system
    actual_bonds = _bond_indices(topology.topology)
    bond_targets, angle_targets = {}, {}
    ambiguous_angles = set()
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            for i in range(force.getNumBonds()):
                a, b, length, _ = force.getBondParameters(i)
                if pair(a, b) in actual_bonds:
                    bond_targets[pair(a, b)] = length.value_in_unit(ANGSTROM)
        if isinstance(force, mm.HarmonicAngleForce):
            for i in range(force.getNumAngles()):
                a, b, c, angle, _ = force.getAngleParameters(i)
                indices, target = canonical((a, b, c)), angle.value_in_unit(unit.degree)
                if indices in angle_targets and abs(angle_targets[indices] - target) > 1e-6:
                    ambiguous_angles.add(indices)
                angle_targets[indices] = target
    bond_keys, angle_keys = list(bond_targets), list(angle_targets)
    bond_final = _bond_values(after, bond_keys)
    angle_final = _angle_values(after, angle_keys)

    # Force-field residuals include reconstructed atoms. Input-to-final drift
    # against a deposited structure uses only atoms observed in that structure.
    bond_reference, angle_reference = bond_keys, angle_keys
    if topology.provenance.get("geometry_reference") == "observed_atom_coordinates":
        observed = topology.source_atoms.keys()
        bond_reference = [key for key in bond_keys if all(index in observed for index in key)]
        angle_reference = [key for key in angle_keys if all(index in observed for index in key)]

    metal_donors = {}
    bonded_donors = {}
    bonded_contacts = []
    for first, second in topology.coordination_pairs:
        fixed = pair(first, second) in actual_bonds
        if fixed:
            bonded_contacts.append((first, second))
        for ion, donor in ((first, second), (second, first)):
            atom = topology.structure.atoms[ion]
            if atom.atomic_number > 0 and gemmi.Element(atom.atomic_number).is_metal:
                metal_donors.setdefault(ion, set()).add(donor)
                if fixed:
                    bonded_donors.setdefault(ion, set()).add(donor)
    metal_angles = [(first, ion, second) for ion, donors in metal_donors.items()
                    for first, second in combinations(sorted(donors), 2)]
    bonded_angles = [(first, ion, second) for ion, donors in bonded_donors.items()
                     for first, second in combinations(sorted(donors), 2)]
    reference_before = _angle_values(before, angle_reference)
    reference_after = _angle_values(after, angle_reference)
    measured = {
        "bond_error_angstrom": _drift_metric(bond_keys, bond_final - list(bond_targets.values())),
        "bond_drift_angstrom": _drift_metric(
            bond_reference, _bond_values(after, bond_reference) - _bond_values(before, bond_reference),
        ),
        "angle_error_degrees": _drift_metric(angle_keys, angle_final - list(angle_targets.values())),
        "angle_drift_degrees": _drift_metric(angle_reference, reference_after - reference_before),
        "metal_distance_drift_angstrom": _drift_metric(topology.coordination_pairs, _bond_values(after, topology.coordination_pairs) - _bond_values(before, topology.coordination_pairs)),
        "metal_angle_drift_degrees": _drift_metric(metal_angles, _angle_values(after, metal_angles) - _angle_values(before, metal_angles)),
        "bonded_metal_distance_drift_angstrom": _drift_metric(
            bonded_contacts, _bond_values(after, bonded_contacts) - _bond_values(before, bonded_contacts),
        ),
        "bonded_metal_angle_drift_degrees": _drift_metric(
            bonded_angles, _angle_values(after, bonded_angles) - _angle_values(before, bonded_angles),
        ),
    }
    if angle_repair_limit_degrees is not None:
        measured["input_angle_repair"] = _input_angle_repairs(
            angle_reference, reference_before, reference_after, angle_targets,
            topology.source_atoms, ambiguous_angles, angle_repair_limit_degrees,
        )
    return measured


def _d_stereochemistry_checks(topology, before, minimized, after):
    results = []
    for site in topology.provenance.get("d_residues", []):
        for record in site["stereocenters"]:
            center, *neighbors = record["atom_indices"]
            volumes = {
                stage: float(np.linalg.det(xyz[neighbors] - xyz[center]))
                for stage, xyz in (("initial", before), ("minimized", minimized), ("equilibrated", after))
            }
            handedness = np.sign(record["signed_volume_angstrom3"])
            results.append({
                "site": site["site"], "center": record["center"], "ccd_cip": record["ccd_cip"],
                "signed_volume_angstrom3": volumes,
                "passed": all(handedness * volume > 1.0 for volume in volumes.values()),
            })
    return results


def _sample(context):
    state = context.getState(getEnergy=True, getPositions=True)
    xyz = state.getPositions(asNumpy=True)
    energy = state.getPotentialEnergy().value_in_unit(KJ) / KCAL_TO_KJ
    if not isfinite(energy) or not np.isfinite(xyz.value_in_unit(ANGSTROM)).all():
        raise ValueError("OpenMM produced nonfinite geometry or potential energy")
    return energy, xyz


def run_quality_control(
    topology: TopologyIR,
    output_dir: Path,
    *,
    steps: int = 100,
    temperature_kelvin: float = 300.0,
    timestep_femtoseconds: float = 1.0,
    max_minimization_steps: int = 500,
    expected_charge_e: float | None = None,
    platform_name: str = "CPU",
    seed: int = 2026,
    cluster: dict | None = None,
    scans: Sequence[dict] = (),
    surface_topology: TopologyIR | None = None,
    charge_tolerance_e: float = 1e-4,
    max_bond_drift_angstrom: float = 0.35,
    max_angle_drift_degrees: float = 40.0,
    max_metal_distance_drift_angstrom: float = 0.5,
    max_metal_angle_drift_degrees: float = 25.0,
    min_scan_pearson_r: float = 0.8,
    max_scan_rmse_kcal_mol: float = 3.0,
    repair_input_angle_outliers: bool = False,
) -> dict:
    """Minimize, run short NVT equilibration, and record measurable quality gates."""
    if type(steps) is not int or steps < 0 or type(max_minimization_steps) is not int or max_minimization_steps < 1:
        raise ValueError("steps must be nonnegative and the minimization limit must be positive")
    if type(seed) is not int or not 0 < seed < 2**31:
        raise ValueError("seed must be a positive signed 32-bit integer")
    thresholds = (
        temperature_kelvin, timestep_femtoseconds, charge_tolerance_e,
        max_bond_drift_angstrom, max_angle_drift_degrees, max_metal_distance_drift_angstrom,
        max_metal_angle_drift_degrees, max_scan_rmse_kcal_mol,
    )
    if any(not isfinite(value) or value <= 0 for value in thresholds) or not -1 <= min_scan_pearson_r <= 1:
        raise ValueError("invalid QC simulation settings or thresholds")
    expected = topology.provenance["expected_charge_e"] if expected_charge_e is None else expected_charge_e
    if not isfinite(expected):
        raise ValueError("expected charge must be finite")

    integrator = mm.LangevinMiddleIntegrator(
        temperature_kelvin * unit.kelvin, 1 / unit.picosecond, timestep_femtoseconds * unit.femtosecond,
    )
    integrator.setRandomNumberSeed(seed)
    context = _context(topology.system, integrator, platform_name)
    try:
        context.setPositions(topology.positions)
        context.applyConstraints(1e-6)
        context.computeVirtualSites()
        initial, input_positions = _sample(context)
        mm.LocalEnergyMinimizer.minimize(context, maxIterations=max_minimization_steps)
        minimized, minimized_positions = _sample(context)
        if steps:
            context.setVelocitiesToTemperature(temperature_kelvin * unit.kelvin, seed)
            integrator.step(steps)
        equilibrated, final_positions = _sample(context)
    finally:
        del context, integrator

    before = input_positions.value_in_unit(ANGSTROM)
    after = final_positions.value_in_unit(ANGSTROM)
    drift = _geometry_checks(
        topology, before, after,
        angle_repair_limit_degrees=max_angle_drift_degrees if repair_input_angle_outliers else None,
    )
    actual_charge = topology.charge_e
    gates = [
        {"name": "total_charge", "value": abs(actual_charge - expected), "maximum": charge_tolerance_e},
        {"name": "energy_minimization", "value": minimized - initial, "maximum": 1e-4},
    ]
    for key, limit in (
        ("bond_error_angstrom", max_bond_drift_angstrom), ("angle_error_degrees", max_angle_drift_degrees),
        ("bond_drift_angstrom", max_bond_drift_angstrom), ("angle_drift_degrees", max_angle_drift_degrees),
        ("metal_distance_drift_angstrom", max_metal_distance_drift_angstrom),
        ("metal_angle_drift_degrees", max_metal_angle_drift_degrees),
    ):
        metric = f"bonded_{key}" if key.startswith("metal_") else key
        repair = drift.get("input_angle_repair")
        if key == "angle_drift_degrees" and repair is not None and repair["accepted"]:
            metric = "remaining_angle_drift_degrees"
            measurement = repair[metric]
        else:
            measurement = drift[metric]
        value = measurement["max"]
        if value is not None:
            gate = {"name": key, "value": value, "maximum": limit}
            if metric != key:
                gate["metric"] = metric
            gates.append(gate)
    for gate in gates:
        gate["passed"] = gate["value"] <= gate["maximum"]
    stereochemistry = _d_stereochemistry_checks(
        topology, before, minimized_positions.value_in_unit(ANGSTROM), after,
    )
    if stereochemistry:
        changed = sum(not center["passed"] for center in stereochemistry)
        gates.append({"name": "d_residue_stereochemistry", "value": changed, "maximum": 0, "passed": changed == 0})

    surfaces = []
    for scan in scans:
        qm = np.asarray(scan["qm_energies_hartree"], dtype=float) * HARTREE_TO_KCAL_MOL
        comparison = surface_topology if surface_topology is not None else topology
        mechanics = evaluate_mm_surface(comparison, scan, cluster=cluster, platform_name=platform_name)
        result = compare_surfaces(qm, mechanics)
        result["torsion_atoms"] = scan.get("atoms")
        result["passes_correlation"] = result["pearson_r"] is not None and result["pearson_r"] >= min_scan_pearson_r
        result["passes_rmse"] = result["relative_energy_rmse_kcal_mol"] <= max_scan_rmse_kcal_mol
        result["minimum_pearson_r"] = min_scan_pearson_r
        result["maximum_rmse_kcal_mol"] = max_scan_rmse_kcal_mol
        surfaces.append(result)

    fit_diagnostics = (topology.provenance.get("fit") or {}).get("diagnostics", {})
    flagged = [entry for entry in topology.diagnostics if entry.get("level") == "warning"]
    if isinstance(fit_diagnostics, dict):
        for family, details in fit_diagnostics.items():
            if isinstance(details, dict):
                flagged.extend(
                    {"level": "warning", "code": "fit_warning", "component": family, "message": warning}
                    for warning in details.get("warnings", [])
                )
    report = {
        "schema_version": 1,
        "passed": all(gate["passed"] for gate in gates) and all(result["passes_correlation"] and result["passes_rmse"] for result in surfaces),
        "forcefield": topology.forcefield,
        "water_model": topology.provenance["water_model"],
        "simulation": {
            "platform": platform_name, "temperature_kelvin": temperature_kelvin, "timestep_femtoseconds": timestep_femtoseconds,
            "minimization_limit": max_minimization_steps, "equilibration_steps": steps, "seed": seed,
        },
        "potential_energy_kcal_mol": {"initial": initial, "minimized": minimized, "equilibrated": equilibrated},
        "total_charge_e": {"expected": expected, "actual": actual_charge, "error": actual_charge - expected},
        "geometry": drift, "geometry_reference": topology.provenance.get("geometry_reference", "assembled_atom_coordinates"),
        "gates": gates, "qm_mm_surfaces": surfaces,
        "qm_mm_reference": {
            "scope": (surface_topology.provenance.get("system_scope", "provided_mm_model") if surface_topology is not None else "assembled_system"),
            "forcefield": (surface_topology or topology).forcefield,
            "provenance": (surface_topology or topology).provenance,
        } if scans else None,
        "diagnostics": topology.diagnostics,
        "fit_diagnostics": fit_diagnostics,
        "flagged_parameters": flagged,
        "provenance": topology.provenance,
        "artifacts": {"minimized": "minimized.cif", "equilibrated": "equilibrated.cif", "report": "qc-report.json"},
    }
    if stereochemistry:
        report["d_residue_stereochemistry"] = stereochemistry
    _write_qc(output_dir, topology.topology, minimized_positions, final_positions, report)
    return report


def _write_qc(output_dir, topology, minimized, final, report):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / name for name in report["artifacts"].values()]
    if any(path.exists() for path in paths):
        raise FileExistsError("the QC output directory already has result artifacts")
    with TemporaryDirectory(dir=output_dir, prefix=".qc-") as tmp:
        stage = Path(tmp)
        for path, coordinates in zip(paths[:2], (minimized, final)):
            with (stage / path.name).open("w", encoding="utf-8") as output:
                app.PDBxFile.writeFile(topology, coordinates, output, keepIds=True)
        _json_dump(stage / paths[-1].name, report)
        for path in paths:
            (stage / path.name).replace(path)

