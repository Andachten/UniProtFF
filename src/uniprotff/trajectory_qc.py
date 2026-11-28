"""Verify completed GROMACS production artifacts and inspect their physical geometry."""

from __future__ import annotations

import fcntl
import math
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from . import simulation
from .storage import digest_file, read_json, write_json


THERMO_UNITS = {"Potential": "kJ/mol", "Temperature": "K", "Pressure": "bar", "Density": "kg/m^3"}
SOURCE_ARTIFACTS = ("prod.tpr", "prod.xtc", "prod.edr", "prod.cpt", "prod.log", "plan.json")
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
    if topology.get("atom_index_base") != 0 or not atoms or any(atom.get("index") != i for i, atom in enumerate(atoms)):
        return {"status": "unavailable", "reason": "topology export has no contiguous zero-based atom map"}, []
    if any("atomic_number" not in atom or "residue" not in atom for atom in atoms):
        return {"status": "unavailable", "reason": "topology atom map lacks elements or residue membership"}, []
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


def _input_integrity(plan: dict, directory: Path) -> tuple[dict, Path | None, list[str]]:
    missing, changed = [], []
    location = plan.get("exports")
    if not location:
        return {"status": "unavailable", "reason": "production plan has no exported-input location"}, None, []
    exports = Path(location)
    if not exports.is_absolute():
        candidate = directory / exports
        exports = candidate if candidate.is_dir() else exports.resolve()
    expected = plan.get("inputs_sha256", {})
    for name, digest in expected.items():
        source = exports / name
        if not source.is_file():
            missing.append(name)
        elif digest_file(source) != digest:
            changed.append(name)
    export_report = exports / "export-report.json"
    mapping = exports / "topology-ir.json"
    if export_report.is_file() and mapping.is_file():
        declared = read_json(export_report).get("artifact_sha256", {}).get(mapping.name)
        if declared and digest_file(mapping) != declared:
            changed.append(mapping.name)
    issues = [f"production inputs changed after export or planning: {', '.join(sorted(changed))}"] if changed else []
    checked_count = len(expected) - len(missing) - len(set(changed) & expected.keys())
    return {
        "status": "failed" if changed else "partial" if missing or not expected else "verified",
        "exports": str(exports), "matching_files": checked_count, "missing_files": sorted(missing),
        "changed_files": sorted(changed),
    }, mapping if mapping.is_file() and not changed else None, issues


def _production_setup(plan: dict) -> tuple[dict, int, int, float]:
    if not isinstance(plan.get("stages"), dict) or not isinstance(prod := plan["stages"].get("prod"), dict):
        raise ValueError("production plan does not document its production stage")
    steps, stride = int(prod["nsteps"]), int(prod["nstxout-compressed"])
    dt = float(prod.get("dt", simulation.DT_PS))
    target = float(plan.get("target_production_ns", steps * dt / 1000))
    if (
        steps < 1 or stride < 1 or not math.isfinite(dt) or dt <= 0
        or not math.isclose(steps * dt, target * 1000, rel_tol=0, abs_tol=1e-4)
        or float(prod.get("tinit", 0)) != 0 or int(prod.get("init-step", 0)) != 0
    ):
        raise ValueError("invalid or unsupported production timing in plan.json")
    return prod, steps, stride, dt


def _run_trajectory_qc(directory: Path, gmx: Path, verification: dict | None = None) -> dict:
    path = directory / "trajectory-qc.json"
    work = Path(tempfile.mkdtemp(prefix="trajectory-qc-", dir=directory))
    report = {
        "schema_version": 1, "passed": False, "status": "blocked", "report": str(path),
        "run": str(directory), "native_artifacts": str(work), "checks": {}, "reasons": [],
        "geometry": {"status": "unavailable"}, "thermodynamics": {},
    }
    issues = report["reasons"]
    try:
        plan = read_json(directory / "plan.json")
        version_path = work / "gmx-version.log"
        version_path.write_text(simulation.gromacs_version(gmx))
        report["engine"] = {"executable": str(gmx), "version": "2026.4", "version_log": str(version_path)}
        prod, steps, stride, dt = _production_setup(plan)
        integrity, mapping, source_issues = _input_integrity(plan, directory)
        report["checks"]["export_inputs"] = integrity
        issues.extend(source_issues)
        if verification is None:
            duration = simulation.production_report(gmx, directory, steps, stride, dt=dt, evidence_dir=work)
            thermo = work / "thermo.xvg"
        else:
            duration = verification
            thermo = directory / "thermo.xvg"
        verification_path = directory / "verification.json"
        previous = read_json(verification_path) if verification_path.is_file() else {}
        fields = ("trajectory_sha256", "checkpoint_sha256", "energy_sha256", "topology_sha256")
        changed = [key for key in fields if previous.get(key) and previous[key] != duration.get(key)]
        if changed:
            issues.append("production artifacts changed after verification: " + ", ".join(changed))
        report["checks"]["production_artifacts"] = {
            "status": "failed" if changed else "verified", "elapsed_ns": duration["elapsed_ns"],
            "ten_ns_verified": bool(duration["elapsed_ns"] >= 10.0 and not changed),
            "frames": duration["trajectory_frames"], "first_time_ps": duration["first_time_ps"],
            "last_time_ps": duration["last_time_ps"], "trajectory_stride_steps": stride,
            "periodic_box_frames": duration.get("box_frames"), "trajectory_atoms": duration.get("trajectory_atoms"),
            "previous_verification": str(verification_path) if previous else None,
        }
        digests = dict(zip(("prod.xtc", "prod.cpt", "prod.edr", "prod.tpr"),
                           (duration.get(key) for key in fields), strict=True))
        for name in SOURCE_ARTIFACTS:
            if digests.get(name) is None and (source := directory / name).is_file():
                digests[name] = digest_file(source)
        report["source_sha256"] = digests
        prod_log = directory / "prod.log"
        if prod_log.is_file():
            try:
                simulation.healthy_log(prod_log)
            except RuntimeError as exc:
                issues.append(str(exc))
                report["checks"]["dynamics_log"] = {"status": "failed"}
            else:
                report["checks"]["dynamics_log"] = {"status": "verified"}
        else:
            report["checks"]["dynamics_log"] = {"status": "unavailable"}
        summary, thermo_issues = _thermo(thermo, prod, duration["elapsed_ps"], dt)
        report["thermodynamics"] = {**summary, "source": str(thermo)}
        report["checks"]["thermodynamics"] = {"status": "failed" if thermo_issues else "verified"}
        issues.extend(thermo_issues)
        if mapping is not None:
            temperature = summary["observables"]["Temperature"]["mean"]
            report["geometry"], geometry_issues = _geometry(gmx, directory, work, mapping, duration, temperature)
            issues.extend(geometry_issues)
        else:
            report["geometry"]["reason"] = "verified topology atom map unavailable"
        report.update(status="failed" if issues else "passed", passed=not issues)
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        issues.append(str(exc))
    write_json(path, report)
    return report


def run_trajectory_qc(run_dir: Path, *, gmx: Path | None = None) -> dict:
    """Recheck a completed production directory using its original sampling plan."""
    directory = Path(run_dir).resolve()
    if not directory.is_dir():
        raise ValueError(f"production directory does not exist: {directory}")
    gmx = simulation.gromacs_executable(gmx)
    with (directory / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"a production or quality check is active in {directory}") from exc
        return _run_trajectory_qc(directory, gmx)
