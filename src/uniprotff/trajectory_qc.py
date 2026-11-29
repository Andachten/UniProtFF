"""Verify completed GROMACS production artifacts and inspect their physical geometry."""

from __future__ import annotations

import math
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from . import simulation
from .production_evidence import (
    finish_trajectory_qc, inspect_artifacts, locate_exports, summarize_evidence,
    trajectory_report, valid_digest, write_production_status,
)
from .storage import artifact_lock, digest_file, read_json


THERMO_UNITS = {"Potential": "kJ/mol", "Temperature": "K", "Pressure": "bar", "Density": "kg/m^3"}
SOURCE_ARTIFACTS = ("prod.tpr", "prod.xtc", "prod.edr", "prod.cpt", "prod.log")
LEGACY_HASH_KEYS = {
    "prod.xtc": "trajectory_sha256", "prod.cpt": "checkpoint_sha256",
    "prod.edr": "energy_sha256", "prod.tpr": "topology_sha256",
}
ROUTINE_BOND = "intra_residue_covalent"
SPECIAL_BONDS = ("inter_residue_covalent", "bonded_coordination", "nonbonded_coordination")
SELECTION_SIZE = 48
RT = 0.00198720425864083  # kcal / (mol K)


def _thermo(thermo: Path, settings: dict, duration_ps: float, dt: float) -> tuple[dict, list[str]]:
    with thermo.open() as stream:
        values = np.loadtxt((line for line in stream if not line.startswith(("@", "#"))), ndmin=2)
    if not len(values) or values.shape[1] != 5 or not np.isfinite(values).all():
        raise ValueError("production thermodynamic series is incomplete or nonfinite")
    times = values[:, 0]
    stride = int(settings["nstenergy"]) * dt if "nstenergy" in settings else None
    issues = []
    if abs(times[0]) > 1e-3 or np.any(np.diff(times) <= 0) or times[-1] > duration_ps + 1e-3:
        issues.append("thermodynamics timestamps are outside the production interval or nonmonotonic")
    if stride is not None and stride > 0:
        expected = np.arange(round(duration_ps / dt) // int(settings["nstenergy"]) + 1) * stride
        regular = times[:-1] if len(times) == len(expected) + 1 and abs(times[-1] - duration_ps) <= 1e-3 else times
        if len(regular) != len(expected) or not np.allclose(regular, expected, rtol=0, atol=1e-3):
            issues.append("thermodynamics series does not cover the configured sampling schedule")
    if np.any(values[:, 2] <= 0) or np.any(values[:, 4] <= 0):
        issues.append("production temperature or density is nonpositive")
    observables = {}
    for index, (name, units) in enumerate(THERMO_UNITS.items(), start=1):
        array = values[:, index]
        low, high = np.percentile(array, [5, 95])
        observables[name] = {
            "unit": units, "min": float(array.min()), "max": float(array.max()),
            "mean": float(array.mean()), "standard_deviation": float(array.std()),
            "p05": float(low), "p95": float(high),
            "first": float(array[0]), "last": float(array[-1]),
        }
    return {
        "samples": len(times), "first_time_ps": float(times[0]), "last_time_ps": float(times[-1]),
        "configured_stride_ps": stride, "observables": observables,
        "target_temperature_kelvin": settings.get("ref-t"), "target_pressure_bar": settings.get("ref-p"),
        "pressure_assessment": "instantaneous pressure is summarized without a pressure threshold",
        "acceptance": "finite series on the sampling schedule with positive absolute temperature and density",
    }, issues


def _endpoints(indices: list[int], atom_count: int) -> tuple[int, int]:
    if len(indices) != 2 or any(type(index) is not int or not 0 <= index < atom_count for index in indices):
        raise ValueError(f"invalid two-atom selection in topology map: {indices}")
    first, second = sorted(indices)
    if first == second:
        raise ValueError(f"self pair in topology map: {indices}")
    return first, second


def _measurements(topology: dict) -> list[dict]:
    atoms = topology["atoms"]
    def coordination_pairs(pairs):
        return {_endpoints(indices, len(atoms)) for indices in pairs}

    sites = topology.get("provenance", {}).get("metal_sites", [])
    metal_contacts = coordination_pairs(topology.get("coordination_pairs", []))
    metal_contacts.update(coordination_pairs([site["atom_index"], index]
                                            for site in sites for index in site.get("contacts", [])))
    measurements = {}
    for bond in topology.get("bonds", []):
        key = _endpoints(bond["atoms"], len(atoms))
        equilibrium = bond.get("length_angstrom")
        strength = bond.get("k_kcal_mol_angstrom2")
        if not isinstance(equilibrium, (float, int)) or not math.isfinite(equilibrium) or equilibrium <= 0:
            continue
        first, second = (atoms[index] for index in key)
        if any(atom.get("atomic_number", 0) <= 1 for atom in (first, second)):
            continue
        kind = ROUTINE_BOND
        if key in metal_contacts:
            kind = "bonded_coordination"
        elif first["residue"] != second["residue"]:
            kind = "inter_residue_covalent"
        measurements[key] = {
            "kind": kind, "atoms": list(key), "equilibrium_angstrom": equilibrium,
            "force_constant_kcal_mol_angstrom2": strength,
        }
    for key in sorted(metal_contacts - measurements.keys()):
        measurements[key] = {"kind": "nonbonded_coordination", "atoms": list(key)}
    return list(measurements.values())


def _distance_rows(
    raw: Path, measurements: list[dict], duration: dict, temperature: float,
) -> tuple[dict, list[dict], list[dict]]:
    count = len(measurements)
    minimum = np.full(count, np.inf)
    maximum = np.full(count, -np.inf)
    mean = np.zeros(count)
    squared_difference = np.zeros(count)
    equilibrium = np.array([pair.get("equilibrium_angstrom", np.nan) for pair in measurements])
    peak_deviation = np.zeros(count)
    timing_error = 0.0
    frame_count = 0
    stride = duration["trajectory_stride_steps"] * duration["dt_ps"]
    with raw.open() as stream:
        for line in stream:
            if not line.strip() or line.startswith(("#", "@")):
                continue
            row = np.fromstring(line, sep=" ")
            if len(row) != count + 1 or not np.isfinite(row).all() or np.any(row[1:] < 0):
                raise ValueError("the distance series has missing or invalid trajectory measurements")
            timing_error = max(timing_error, abs(row[0] - duration["first_time_ps"] - frame_count * stride))
            frame_count += 1
            distances = row[1:] * 10  # GROMACS distance output is in nm.
            minimum = np.minimum(minimum, distances)
            maximum = np.maximum(maximum, distances)
            delta = distances - mean
            mean += delta / frame_count
            squared_difference += delta * (distances - mean)
            peak_deviation = np.fmax(peak_deviation, np.abs(distances - equilibrium))
    if frame_count != duration["trajectory_frames"] or timing_error > 1e-3:
        raise ValueError("geometry samples do not match the verified trajectory schedule")

    # Deliberately coarse covalent sanity bounds. Pressure and nonbonded contacts
    # have no universal instantaneous limits.
    outlier_mask = (minimum < 0.5 * equilibrium) | (maximum > 2 * equilibrium)
    routine_outliers = []
    special = []
    for index, pair in enumerate(measurements):
        if pair["kind"] == ROUTINE_BOND and not outlier_mask[index]:
            continue
        result = {
            **pair, "min_angstrom": float(minimum[index]), "max_angstrom": float(maximum[index]),
            "mean_angstrom": float(mean[index]),
            "standard_deviation_angstrom": float(math.sqrt(max(squared_difference[index], 0.0) / frame_count)),
            "passed": bool(not outlier_mask[index]) if "equilibrium_angstrom" in pair else None,
        }
        force_constant = pair.get("force_constant_kcal_mol_angstrom2")
        if force_constant and temperature > 0:
            result["peak_harmonic_energy_in_kbt"] = float(0.5 * force_constant * peak_deviation[index] ** 2 / (RT * temperature))
        (routine_outliers if pair["kind"] == ROUTINE_BOND else special).append(result)
    class_counts = Counter(pair["kind"] for pair in measurements)
    return {
        "frames": frame_count, "pairs": count,
        "pair_counts": {kind: class_counts[kind] for kind in (ROUTINE_BOND, *SPECIAL_BONDS)},
        "failed_covalent_pairs": int(np.count_nonzero(outlier_mask)),
    }, special, routine_outliers


def _coordination_angles(
    gmx: Path, directory: Path, work: Path, topology: dict, pairs: list[dict],
    duration: dict, temperature: float,
) -> dict:
    bonded = {tuple(pair["atoms"]) for pair in pairs if pair["kind"] == "bonded_coordination"}
    angles = [
        angle for angle in topology.get("angles", [])
        if len(atoms := angle.get("atoms", [])) == 3
        and tuple(sorted(atoms[:2])) in bonded and tuple(sorted(atoms[1:])) in bonded
        and isinstance(angle.get("angle_degrees"), (int, float))
    ]
    if not angles:
        return {"status": "no_applicable_terms", "angles": []}
    selections = work / "coordination-angles.sel"
    selections.write_text("".join(
        " plus ".join(f"atomnr {index + 1}" for index in term["atoms"]) + ";\n" for term in angles
    ))
    xvg, log = work / "coordination-angles.xvg", work / "coordination-angle-gromacs.log"
    simulation.command(gmx, [
        "gangle", "-g1", "angle", "-s", directory / "prod.tpr", "-f", directory / "prod.xtc",
        "-sf", selections, "-oall", xvg, "-xvg", "none", "-pbc", "yes", "-rmpbc", "yes",
    ], work, log)
    values = np.loadtxt(xvg, ndmin=2)
    times = duration["first_time_ps"] + np.arange(duration["trajectory_frames"]) * (
        duration["trajectory_stride_steps"] * duration["dt_ps"]
    )
    if values.shape != (len(times), len(angles) + 1) or not np.isfinite(values).all() or not np.allclose(
        values[:, 0], times, rtol=0, atol=1e-3,
    ):
        raise ValueError("bonded coordination angle samples do not match the verified trajectory schedule")
    results = []
    atoms = topology["atoms"]
    for angle, samples in zip(angles, values[:, 1:].T, strict=True):
        target = angle["angle_degrees"]
        delta = samples - target
        peak = float(np.max(np.abs(delta)))
        rms_deviation = float(np.sqrt(np.mean(delta * delta)))
        result = {
            "atoms": angle["atoms"], "source_atoms": [atoms[index].get("source") for index in angle["atoms"]],
            "equilibrium_degrees": target, "mean_degrees": float(samples.mean()),
            "min_degrees": float(samples.min()), "max_degrees": float(samples.max()),
            "rms_deviation_degrees": rms_deviation,
        }
        strength = angle.get("k_kcal_mol_rad2")
        if isinstance(strength, (int, float)) and strength > 0 and temperature > 0:
            thermal_width = math.degrees(math.sqrt(RT * temperature / strength))
            result["harmonic_thermal_width_degrees"] = thermal_width
            result["rms_deviation_in_thermal_widths"] = rms_deviation / thermal_width
            result["review"] = rms_deviation > 3 * thermal_width
            result["peak_harmonic_energy_in_kbt"] = 0.5 * strength * math.radians(peak) ** 2 / (RT * temperature)
        results.append(result)
    review_count = sum(term.get("review", False) for term in results)
    return {"status": "review" if review_count else "measured", "angles": results, "review_count": review_count,
            "gromacs_log": str(log), "time_series": str(xvg),
            "review_basis": "RMS deviation exceeds three isolated harmonic thermal widths; site interactions may contribute"}


def _geometry(
    gmx: Path, directory: Path, work: Path, mapping: Path, duration: dict, temperature: float,
) -> tuple[dict, list[str]]:
    topology = read_json(mapping)
    atoms = topology.get("atoms", [])
    if (
        topology.get("atom_index_base") != 0 or not isinstance(atoms, list) or not atoms
        or any(not isinstance(atom, dict) or type(atom.get("index")) is not int or atom["index"] != i
               for i, atom in enumerate(atoms))
    ):
        raise ValueError("topology export has no contiguous zero-based atom map")
    if any(type(atom.get("atomic_number")) is not int or "residue" not in atom for atom in atoms):
        raise ValueError("topology atom map lacks elements or residue membership")
    if duration.get("trajectory_atoms") is not None and len(atoms) != duration["trajectory_atoms"]:
        raise ValueError("trajectory particle count does not match the topology atom map")
    measurements = _measurements(topology)
    evidence = {
        "atom_map": str(mapping), "atom_map_sha256": digest_file(mapping),
        "forcefield": topology.get("forcefield"), "water_model": topology.get("water_model"),
        "model": "modelled heavy-atom covalent bonds and recorded metal coordination contacts",
        "covalent_distance_bounds": {"lower_ratio": 0.5, "upper_ratio": 2.0,
                                      "basis": "gross collapse or rupture relative to the topology equilibrium length"},
        "nonbonded_contacts": "descriptive minimum-image distances; donor exchange is permitted",
        "periodic_boundary_treatment": "GROMACS distance -pbc yes -rmpbc yes",
    }
    if not measurements:
        return {"status": "no_applicable_pairs", **evidence}, []
    selections = work / "atom-pairs.sel"
    with selections.open("w") as stream:
        for start in range(0, len(measurements), SELECTION_SIZE):
            group = measurements[start:start + SELECTION_SIZE]
            stream.write(" plus ".join(f"atomnr {index + 1}" for pair in group for index in pair["atoms"]) + ";\n")
    log = work / "geometry-gromacs.log"
    with tempfile.TemporaryDirectory(prefix="distances-", dir=work) as scratch:
        raw = Path(scratch) / "distances.xvg"
        simulation.command(gmx, [
            "distance", "-s", directory / "prod.tpr", "-f", directory / "prod.xtc", "-sf", selections,
            "-oall", raw, "-xvg", "none", "-pbc", "yes", "-rmpbc", "yes",
        ], work, log)
        stats, special, outliers = _distance_rows(raw, measurements, duration, temperature)
    for pair in (*special, *outliers):
        pair["atom_identities"] = [
            {name: atoms[index].get(name) for name in ("index", "name", "residue", "source")} for index in pair["atoms"]
        ]
    issues = []
    if stats["failed_covalent_pairs"]:
        issues.append(f'{stats["failed_covalent_pairs"]} covalent pairs exceeded the gross distance bounds')
    return {
        "status": "failed" if issues else "verified", **evidence, **stats,
        "gromacs_log": str(log), "atom_pair_selections": str(selections),
        "special_pair_statistics": special, "routine_bond_outliers": outliers,
        "bonded_coordination_angles": _coordination_angles(gmx, directory, work, topology, measurements,
                                                          duration, temperature),
    }, issues


def _input_integrity(plan: dict, directory: Path, exports: Path | None = None) -> tuple[dict, Path]:
    exports = exports if exports is not None else locate_exports(directory, plan.get("exports"))
    mapping = exports / "topology-ir.json"
    expected = plan.get("inputs_sha256")
    if (
        not isinstance(expected, dict) or not {"system.top", "system.gro", "system.itp"} <= expected.keys()
        or not all(Path(name).name == name and valid_digest(value) for name, value in expected.items())
    ):
        return {"status": "incomplete", "reason": "production plan lacks valid exported-input SHA-256 values"}, mapping
    recorded = plan.get("topology_ir_sha256")
    if recorded is None and (export_report := exports / "export-report.json").is_file():
        export_hashes = read_json(export_report).get("artifact_sha256", {})
        if isinstance(export_hashes, dict):
            recorded = export_hashes.get(mapping.name)
    names = {*expected, mapping.name}
    hashes = {**expected, **({mapping.name: recorded} if valid_digest(recorded) else {})}
    result = inspect_artifacts(exports, names, hashes)
    if not valid_digest(recorded):
        if result["status"] == "verified":
            result["status"] = "incomplete"
        result["reason"] = "the production plan or export report must record the topology atom map SHA-256"
    return result, mapping


def _previous_hashes(verification: Path) -> dict:
    if not verification.exists():
        return {}
    record = read_json(verification)
    if "recorded_production_sha256" in record:
        hashes = record["recorded_production_sha256"]
    else:
        hashes = {name: record[key] for name, key in LEGACY_HASH_KEYS.items() if record.get(key) is not None}
        if not {"prod.xtc", "prod.cpt"} <= hashes.keys():
            raise ValueError(f"prior verification lacks trajectory or checkpoint SHA-256: {verification}")
    if not isinstance(hashes, dict) or not all(name in SOURCE_ARTIFACTS and valid_digest(value)
                                               for name, value in hashes.items()):
        raise ValueError(f"invalid production SHA-256 values in {verification}")
    return hashes


def _production_setup(plan: dict) -> tuple[dict, int, int, float]:
    if not isinstance(plan.get("stages"), dict) or not isinstance(prod := plan["stages"].get("prod"), dict):
        raise ValueError("production plan does not document its production stage")
    steps, stride = int(prod["nsteps"]), int(prod["nstxout-compressed"])
    dt = float(prod.get("dt", simulation.DT_PS))
    target = float(plan.get("target_production_ns", steps * dt / 1000))
    if (
        steps < 1 or stride < 1 or int(prod["nstenergy"]) < 1 or not math.isfinite(dt) or dt <= 0
        or not math.isclose(steps * dt, target * 1000, rel_tol=0, abs_tol=1e-4)
        or float(prod.get("tinit", 0)) != 0 or int(prod.get("init-step", 0)) != 0
    ):
        raise ValueError("invalid or unsupported production timing in plan.json")
    return prod, steps, stride, dt


def _run_trajectory_qc(
    directory: Path, gmx: Path | None, *, exports: Path | None = None, during_simulate: bool = False,
) -> tuple[dict, dict, dict | None]:
    report = trajectory_report(directory, "GROMACS")
    work = Path(tempfile.mkdtemp(prefix="trajectory-qc-", dir=directory))
    report.update(native_artifacts=str(work), geometry={"status": "unavailable"}, thermodynamics={})
    verification = directory / "verification.json"
    duration, issues = {}, []
    recorded = None
    groups = {"plan": {"status": "incomplete"}, "export_inputs": {"status": "incomplete"},
              "production_artifacts": {"status": "incomplete"}, "verification_record": {"status": "verified"}}
    checked = False
    errors = (OSError, RuntimeError, ValueError, TypeError, KeyError, subprocess.SubprocessError)
    try:
        plan = read_json(directory / "plan.json")
        prod, steps, stride, dt = _production_setup(plan)
        groups["plan"]["status"] = "verified"
        requested_ns = steps * dt / 1000
        report["execution"]["requested_ns"] = requested_ns
        try:
            recorded = _previous_hashes(verification)
        except errors as exc:
            groups["verification_record"] = {"status": "incomplete", "reason": str(exc)}
        native = inspect_artifacts(directory, SOURCE_ARTIFACTS, recorded)
        groups["production_artifacts"] = native
        report["source_sha256"] = {**native["sha256"], "plan.json": digest_file(directory / "plan.json")}
        try:
            groups["export_inputs"], mapping = _input_integrity(plan, directory, exports)
        except errors as exc:
            groups["export_inputs"] = {"status": "incomplete", "reason": str(exc)}
        gmx = gmx if during_simulate else simulation.gromacs_executable(gmx)
        version_path = work / "gmx-version.log"
        version_path.write_text(simulation.gromacs_version(gmx))
        report["engine_details"] = {"executable": str(gmx), "version": "2026.4", "version_log": str(version_path)}
        state = simulation.checkpoint(gmx, directory / "prod.cpt") if "prod.cpt" in native["sha256"] else None
        if state is not None:
            step, time = state
            elapsed = time / 1000
            complete = step == steps and abs(time - steps * dt) <= 1e-4
            report["execution"].update(
                status="completed" if complete else "incomplete", elapsed_ns=elapsed,
                checkpoint_step=step, checkpoint_time_ps=time,
            )
            duration = {"steps": steps, "dt_ps": dt, "elapsed_ns": elapsed, "elapsed_ps": time,
                        "checkpoint_step": step, "checkpoint_time_ps": time}
            if not complete:
                report["reasons"].append(f"production checkpoint reached step {step} at {time:g} ps, requested {steps} steps")
        if "prod.log" in native["sha256"]:
            try:
                simulation.healthy_log(directory / "prod.log", finished=True)
            except ValueError as exc:
                groups["dynamics_log"] = {"status": "incomplete", "reason": str(exc)}
                report["checks"]["dynamics_log"] = {"status": "unavailable"}
            except RuntimeError as exc:
                issues.append(str(exc))
                report["checks"]["dynamics_log"] = {"status": "failed"}
            else:
                report["checks"]["dynamics_log"] = {"status": "verified"}
        if report["execution"]["status"] == "completed" and native["status"] == "verified":
            evidence_dir = directory if during_simulate else work
            hamiltonian = simulation.verify_production_tpr(gmx, directory, work, prod)
            report["checks"]["production_tpr"] = {
                "status": "verified", "scope": "native timing, sampling strides, and nonbonded settings",
                "settings": str(work / "prod-tpr.mdp"),
            }
            duration = simulation.production_report(
                gmx, directory, steps, stride, dt=dt, evidence_dir=evidence_dir,
                checkpoint_state=state, source_sha256=native["sha256"],
            )
            if isinstance(hamiltonian, dict):
                duration["nonbonded_hamiltonian"] = hamiltonian
                report["engine_details"]["nonbonded_hamiltonian"] = hamiltonian
            if recorded is not None:
                recorded = native["sha256"]
            report["checks"]["production_artifacts"] = {
                "status": "verified", "elapsed_ns": duration["elapsed_ns"],
                "ten_ns_verified": duration["elapsed_ns"] >= 10.0,
                "frames": duration["trajectory_frames"], "first_time_ps": duration["first_time_ps"],
                "last_time_ps": duration["last_time_ps"], "trajectory_stride_steps": stride,
                "periodic_box_frames": duration["box_frames"], "trajectory_atoms": duration["trajectory_atoms"],
                "previous_verification": str(verification) if verification.is_file() else None,
            }
            report["execution"]["trajectory_frames"] = duration["trajectory_frames"]
            thermo = evidence_dir / "thermo.xvg"
            summary, thermo_issues = _thermo(thermo, prod, duration["elapsed_ps"], dt)
            report["thermodynamics"] = {**summary, "source": str(thermo)}
            report["checks"]["thermodynamics"] = {"status": "failed" if thermo_issues else "verified"}
            issues.extend(thermo_issues)
            if groups["export_inputs"]["status"] == "verified":
                temperature = summary["observables"]["Temperature"]["mean"]
                report["geometry"], geometry_issues = _geometry(gmx, directory, work, mapping, duration, temperature)
                issues.extend(geometry_issues)
                checked = True
    except errors as exc:
        groups["native_validation"] = {"status": "incomplete", "reason": str(exc)}
    summarize_evidence(report, **groups)
    finish_trajectory_qc(directory, report, checked=checked, issues=issues)
    return report, duration, recorded


def run_trajectory_qc(run_dir: Path, *, gmx: Path | None = None) -> dict:
    """Recheck a completed production directory using its original sampling plan."""
    directory = Path(run_dir).resolve()
    if not directory.is_dir():
        raise ValueError(f"production directory does not exist: {directory}")
    with artifact_lock(directory / "run.lock", RuntimeError(f"a production or quality check is active in {directory}")):
        engine = None
        for filename in ("plan.json", "verification.json"):
            try:
                record = read_json(directory / filename)
            except (OSError, ValueError):
                continue
            if record.get("engine") == "OpenMM" or "stages" in record:
                engine = record.get("engine", "GROMACS")
                break
        if engine == "OpenMM" or (engine is None and (directory / "equilibrated.cpt").exists()):
            from .openmm_production import _verify_openmm

            report, _ = _verify_openmm(directory)
        else:
            report, _, _ = _run_trajectory_qc(directory, gmx)
        write_production_status(directory, report)
        return report
