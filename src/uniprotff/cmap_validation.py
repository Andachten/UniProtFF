"""Independent ORCA conformers for validating a fitted backbone CMAP."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .cluster_identity import cluster_binding
from .cmap_workflow import cmap_geometry_quality, cmap_repair_seeds
from .fitting.common import HARTREE_TO_KCAL_MOL
from .orca import load_xyz
from .quality import _scan_frames, evaluate_mm_surface
from .slurm import SlurmPending
from .storage import artifact_digests, digest_file, fingerprint, read_json, write_json
from .structures import Atom


_LEVEL_FIELDS = ("method", "basis", "charge", "multiplicity", "relativistic", "element_basis")


def _qm_level(settings: dict) -> dict:
    """Compare electronic Hamiltonians independent of parallelism and job type."""
    return {field: settings.get(field) for field in _LEVEL_FIELDS}


def _training_sha256(cluster: dict, surface: dict) -> str:
    fields = ("torsions", "phi_degrees", "psi_degrees", "geometries_angstrom", "qm_energies_hartree")
    return fingerprint({
        "cluster_binding": cluster_binding(cluster),
        "qm_level": _qm_level(surface["qm_settings"]),
        "orca_version": surface.get("orca_version"),
        "scalar_relativity": surface.get("scalar_relativity"),
        **{field: np.asarray(surface[field], dtype=float).tolist() for field in fields},
    })


def _holdout_plan(surface: dict) -> list[dict]:
    """Plan two periodic cuts staggered halfway between the training knots."""
    phi, psi = (np.asarray(surface[name], dtype=float) for name in ("phi_degrees", "psi_degrees"))
    energies = np.asarray(surface["qm_energies_hartree"], dtype=float)
    if (
        any(axis.ndim != 1 or not axis.size or not np.isfinite(axis).all() for axis in (phi, psi))
        or energies.shape != (len(phi), len(psi)) or not np.isfinite(energies).all()
    ):
        raise ValueError("CMAP validation needs a complete finite training surface")
    minimum = np.unravel_index(energies.argmin(), energies.shape)

    def midpoints(axis: np.ndarray, center: float) -> list[float]:
        knots = np.unique(np.round(axis % 360, 9))
        if len(knots) < 4:
            raise ValueError("CMAP validation needs at least four distinct training knots per axis")
        gaps = (np.roll(knots, -1) - knots) % 360
        if not np.allclose(gaps, 360 / len(knots), atol=1e-6, rtol=0):
            raise ValueError("CMAP validation expects a uniform periodic training grid")
        mid = (knots + gaps / 2) % 360
        anchor = int(np.abs((mid - center + 180) % 360 - 180).argmin())
        selected = (anchor + np.round(np.arange(4) * len(mid) / 4).astype(int)) % len(mid)
        return [float(round(value, 8)) for value in mid[selected]]

    phi_points, psi_points = (midpoints(axis, axis[index]) for axis, index in zip((phi, psi), minimum, strict=True))
    cuts = {}
    for value in phi_points:
        cuts[(value, psi_points[0])] = ["phi"]
    for value in psi_points:
        cuts.setdefault((phi_points[0], value), []).append("psi")
    return [{"phi_degrees": a, "psi_degrees": b, "cuts": labels} for (a, b), labels in cuts.items()]


def run_cmap_holdout(
    root: Path, work: Path, cluster: dict, training: dict, atoms: list[Atom], settings, run_stage,
) -> Path:
    """Optimize preregistered conformers whose angles are absent from training."""
    work.mkdir(parents=True, exist_ok=True)
    plan = _holdout_plan(training)
    level = _qm_level(training["qm_settings"])
    if _qm_level(asdict(settings)) != level:
        raise ValueError("independent CMAP settings differ from the training electronic Hamiltonian")
    training_hash = _training_sha256(cluster, training)
    journal = {
        "schema_version": 1, "training_sha256": training_hash,
        "cluster_binding": cluster_binding(cluster), "qm_level": level,
        "planned_points": plan, "minimum_required_points": 4,
    }
    write_json(work / "holdout-plan.json", journal)
    checked = cmap_geometry_quality(cluster, training)
    if checked["uncovered_points"]:
        raise ValueError("CMAP validation needs a verified training surface")
    valid_indices = list(range(checked["grid_points"]))
    rows = []
    for index, target in enumerate(plan, start=1):
        row = {**target, "attempts": []}
        rows.append(row)
        for seed, pose, specification in cmap_repair_seeds(cluster, training, target, valid_indices):
            candidate = [Atom(atom.element, tuple(xyz), atom.source) for atom, xyz in zip(atoms, pose, strict=True)]
            try:
                job, result = run_stage(
                    work / f"point-{index:02d}-seed-{seed:03d}", candidate,
                    replace(settings, task="cmap-point", scan=specification),
                )
            except SlurmPending:
                raise
            except RuntimeError as exc:
                row["attempts"].append({"seed": seed, "status": "failed", "reason": str(exc)})
                continue
            if _qm_level(result["settings"]) != level:
                raise ValueError("ORCA validation used a different electronic Hamiltonian from CMAP training")
            version = result["orca_version"]
            if training.get("orca_version", version) != version:
                raise ValueError("ORCA validation used a different ORCA version from CMAP training")
            xyz = job / result["artifacts"]["final.xyz"]
            positions = [list(atom.position_angstrom) for atom in load_xyz(xyz)]
            pose_report = _pose_quality(cluster, training, target, positions)
            row["attempts"].append({"seed": seed, "status": pose_report["status"], "geometry": pose_report})
            if pose_report["uncovered_points"]:
                continue
            record = job / "result.json"
            artifacts = artifact_digests(root, [xyz.relative_to(root), record.relative_to(root)])
            row.update(
                status="accepted", qm_energy_hartree=result["energy_hartree"], orca_version=version,
                geometries_angstrom=positions, geometry_path=str(xyz.relative_to(root)),
                result_path=str(record.relative_to(root)), artifact_sha256=artifacts,
            )
            break
        row.setdefault("status", "unresolved")
    document = work / "holdout.json"
    write_json(document, {**journal, "points": rows})
    return document


def _pose_quality(cluster: dict, training: dict, angles: dict, positions) -> dict:
    return cmap_geometry_quality(cluster, {
        **training, "phi_degrees": [angles["phi_degrees"]], "psi_degrees": [angles["psi_degrees"]],
        "geometries_angstrom": [positions],
    })


def _verified_holdout(
    cluster: dict, training: dict, holdout: dict, artifact_root: Path,
) -> tuple[list[dict], int]:
    plan = _holdout_plan(training)
    level = _qm_level(training["qm_settings"])
    if (
        holdout.get("schema_version") != 1
        or holdout.get("training_sha256") != _training_sha256(cluster, training)
        or holdout.get("cluster_binding") != cluster_binding(cluster)
        or holdout.get("qm_level") != level
        or holdout.get("planned_points") != plan
        or len(holdout.get("points", ())) != len(plan)
    ):
        raise ValueError("independent CMAP observations differ from their training surface or registered plan")
    accepted = []
    for target, row in zip(plan, holdout["points"], strict=True):
        if any(row.get(field) != value for field, value in target.items()):
            raise ValueError("independent CMAP point differs from its preregistered off-grid angle")
        if row.get("status") != "accepted":
            continue
        geometry, result = row["geometry_path"], row["result_path"]
        expected = row["artifact_sha256"]
        if artifact_digests(artifact_root, [geometry, result]) != expected:
            raise ValueError("independent CMAP ORCA artifacts differ from their provenance checksums")
        result_path = artifact_root / result
        calculation = read_json(result_path)
        calculated_geometry = result_path.parent / calculation["artifacts"]["final.xyz"]
        atoms = load_xyz(artifact_root / geometry)
        positions = [list(atom.position_angstrom) for atom in atoms]
        version = calculation["orca_version"]
        settings = calculation["settings"]
        expected_scan = {
            "torsions": [list(axis) for axis in training["torsions"]],
            "angles_degrees": [target["phi_degrees"], target["psi_degrees"]],
        }
        if (
            settings["task"] != "cmap-point"
            or settings["scan"] != expected_scan
            or calculation["geometry_optimization_converged"] is not True
            or calculated_geometry.resolve() != (artifact_root / geometry).resolve()
            or calculation["artifact_sha256"].get(calculation["artifacts"]["final.xyz"]) != expected[geometry]
            or calculation["energy_hartree"] != row["qm_energy_hartree"]
            or not np.isfinite(row["qm_energy_hartree"])
            or _qm_level(settings) != level
            or version != row["orca_version"]
            or version != training.get("orca_version", version)
            or [atom.element for atom in atoms] != [atom["element"] for atom in cluster["atoms"]]
            or positions != row["geometries_angstrom"]
            or _pose_quality(cluster, training, target, positions)["uncovered_points"]
        ):
            raise ValueError("independent CMAP point differs from its original ORCA result")
        accepted.append(row)
    if len({row["orca_version"] for row in accepted}) > 1:
        raise ValueError("independent CMAP points used different ORCA versions")
    return accepted, len(plan)


def _relative(values: np.ndarray, anchor: int) -> np.ndarray:
    return values - values[anchor]


def _rmse(residual: np.ndarray) -> float:
    return float(np.sqrt(np.mean(residual ** 2)))


def _energy_scores(qm: np.ndarray, mm: np.ndarray, rows: list[dict]) -> dict:
    quantum_minimum = int(qm.argmin())
    minimum = int(mm.argmin())
    residual = _relative(mm, quantum_minimum) - _relative(qm, quantum_minimum)
    cuts = {}
    for cut in ("phi", "psi"):
        indices = [i for i, row in enumerate(rows) if cut in row["cuts"]]
        if len(indices) < 2:
            continue
        reference_span = float(np.ptp(qm[indices]))
        model_span = float(np.ptp(mm[indices]))
        cuts[cut] = {
            "samples": len(indices), "qm_span_kcal_mol": reference_span, "mm_span_kcal_mol": model_span,
            "absolute_error_kcal_mol": abs(model_span - reference_span),
        }
    return {
        "relative_energy_rmse_kcal_mol": _rmse(residual),
        "max_absolute_error_kcal_mol": float(np.max(np.abs(residual))),
        "lowest_sample": [rows[minimum]["phi_degrees"], rows[minimum]["psi_degrees"]],
        "lowest_sample_qm_penalty_kcal_mol": float(qm[minimum] - qm[quantum_minimum]),
        "sampled_barrier_spans": cuts,
    }


def _rmse_change(qm: np.ndarray, parent: np.ndarray, candidate: np.ndarray) -> float:
    anchor = int(qm.argmin())
    reference = _relative(qm, anchor)
    return _rmse(_relative(candidate, anchor) - reference) - _rmse(_relative(parent, anchor) - reference)


def assess_cmap_patch(
    parent, candidate, cluster: dict, training: dict, holdout: dict, *, artifact_root: Path,
    platform_name: str = "CPU",
) -> dict:
    """Compare fixed native and candidate models on the same independent ORCA conformers."""
    rows, planned = _verified_holdout(cluster, training, holdout, artifact_root)
    if parent.forcefield != candidate.forcefield or (
        parent.provenance["water_model"] != candidate.provenance["water_model"]
    ):
        raise ValueError("native and patched CMAP models must use the same parent force field and water model")
    score = {
        "schema_version": 1, "training_sha256": holdout["training_sha256"],
        "forcefield": parent.forcefield, "water_model": parent.provenance["water_model"],
        "qm_level": holdout["qm_level"], "planned_points": planned, "verified_points": len(rows),
        "orca_version": rows[0]["orca_version"] if rows else None,
        "decision": "retain_parent", "status": "insufficient_evidence",
    }
    if len(rows) < 4:
        return {**score, "reason": "at least four independently verified ORCA conformers are required"}
    def atom_keys(model):
        return [(atom.residue.index, atom.residue.name, atom.name, atom.element) for atom in model.topology.atoms()]

    if parent.cluster_atoms != candidate.cluster_atoms or atom_keys(parent) != atom_keys(candidate):
        raise ValueError("native and patched CMAP models need identical particle and cluster maps")
    local_frames = {"geometries_angstrom": [row["geometries_angstrom"] for row in rows]}
    common_frames = {"geometries_angstrom": _scan_frames(parent, local_frames, cluster)}
    qm = np.asarray([row["qm_energy_hartree"] for row in rows], dtype=float)
    qm = (qm - qm.min()) * HARTREE_TO_KCAL_MOL
    native = np.asarray(evaluate_mm_surface(parent, common_frames, platform_name=platform_name))
    patched = np.asarray(evaluate_mm_surface(candidate, common_frames, platform_name=platform_name))
    if not np.isfinite(native).all() or not np.isfinite(patched).all():
        raise ValueError("independent CMAP evaluation produced nonfinite MM energies")
    native_scores, patched_scores = (_energy_scores(qm, model, rows) for model in (native, patched))
    samples = np.arange(len(rows))
    changes = []
    for index in samples:
        others = samples != index
        changes.append(_rmse_change(qm[others], native[others], patched[others]))
    worst_change = max(changes)
    tolerance = 1e-6
    native_barriers = native_scores["sampled_barrier_spans"]
    candidate_barriers = patched_scores["sampled_barrier_spans"]
    criteria = {
        "all_preregistered_points_verified": len(rows) == planned,
        "rmse_improves_under_all_omit_one_checks": worst_change < -tolerance,
        "sampled_minimum_preserved_or_improved": (
            patched_scores["lowest_sample_qm_penalty_kcal_mol"]
            <= native_scores["lowest_sample_qm_penalty_kcal_mol"] + tolerance
        ),
        "sampled_barriers_preserved_or_improved": all(
            value["absolute_error_kcal_mol"] <= native_barriers[cut]["absolute_error_kcal_mol"] + tolerance
            for cut, value in candidate_barriers.items()
        ),
    }
    use_patch = all(criteria.values())
    return {
        **score, "status": "evaluated" if len(rows) == planned else "insufficient_evidence",
        "decision": "adopt_candidate" if use_patch else "retain_parent",
        "reason": (
            "candidate improves held-out errors under every omit-one check and preserves the sampled minimum and barriers"
            if use_patch else "candidate did not meet the complete holdout improvement criteria"
        ),
        "qm_lowest_sample": [rows[int(qm.argmin())]["phi_degrees"], rows[int(qm.argmin())]["psi_degrees"]],
        "native": native_scores, "candidate": patched_scores, "criteria": criteria,
        "comparison_coordinates": "identical parent-ordered Cartesian frames",
        "paired_rmse_change_kcal_mol": _rmse_change(qm, native, patched),
        "omit_one_rmse_change_range_kcal_mol": [min(changes), worst_change],
        "points": [{
            "phi_degrees": row["phi_degrees"], "psi_degrees": row["psi_degrees"],
            "orca_relative_energy_kcal_mol": float(qm[i]),
            "native_relative_energy_kcal_mol": float(native[i] - native[qm.argmin()]),
            "candidate_relative_energy_kcal_mol": float(patched[i] - patched[qm.argmin()]),
        } for i, row in enumerate(rows)],
    }
