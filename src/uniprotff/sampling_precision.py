"""Autocorrelation and uncertainty for observables of verified MD trajectories."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tomllib
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import correlate
from scipy.stats import t as student_t

from .storage import digest_file, fingerprint, read_json, write_json

_REPORT = "sampling-precision.json"
_DEFAULT_PRECISION = {"occupancy": 0.10, "coordination_count": 0.50}
_MIN_BLOCKS = 8


def statistical_inefficiency(values: np.ndarray) -> float:
    """Estimate 1 + 2 sum(rho) with the initial monotone positive pair sequence."""
    centered = values - values.mean()
    covariances = correlate(centered, centered, mode="full", method="fft")[len(values) - 1:]
    if covariances[0] <= 0:
        raise ValueError("a constant series has no estimable autocorrelation")
    paired = covariances[:len(values) // 2 * 2].reshape(-1, 2).sum(axis=1) / covariances[0]
    nonpositive = np.flatnonzero(paired <= 0)
    positive = paired[:nonpositive[0]] if len(nonpositive) else paired
    lower_noise = np.minimum.accumulate(positive)
    return float(np.clip(2 * lower_noise.sum() - 1, 1, len(values)))


def _confidence_interval(values: np.ndarray, bounds: tuple[float, float] | None) -> tuple[list, float]:
    halfwidth = float(student_t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values)))
    center = float(values.mean())
    interval = [center - halfwidth, center + halfwidth]
    if bounds is not None:
        interval = np.clip(interval, *bounds).tolist()
    return interval, halfwidth


def summarize_series(values, stride_ps: float | None, target: float, *, occupancy: bool) -> dict:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("sampling uncertainty requires a finite, nonempty observable series")
    report = {
        "mean": float(values.mean()), "minimum": float(values.min()), "maximum": float(values.max()),
        "samples": len(values), "target_halfwidth": target, "statistical_inefficiency": None,
        "integrated_autocorrelation_ps": None, "effective_samples": None, "confidence_interval_95": None,
    }
    if stride_ps is None:
        return {**report, "status": "irregular_sampling"}
    if len(values) < _MIN_BLOCKS:
        return {**report, "status": "too_few_samples"}
    if np.all(values == values[0]):
        return {**report, "status": "no_observed_variation"}
    inefficiency = statistical_inefficiency(values)
    block_size = max(1, math.ceil(2 * inefficiency))
    blocks = len(values) // block_size
    report.update(
        statistical_inefficiency=inefficiency, integrated_autocorrelation_ps=0.5 * inefficiency * stride_ps,
        effective_samples=len(values) / inefficiency, block_size_frames=block_size, complete_blocks=blocks,
    )
    if blocks < _MIN_BLOCKS:
        return {**report, "status": "too_few_independent_blocks"}
    means = values[:blocks * block_size].reshape(blocks, block_size).mean(axis=1)
    if np.all(means == means[0]):
        return {**report, "status": "no_between_block_variation"}
    interval, halfwidth = _confidence_interval(means, (0.0, 1.0) if occupancy else None)
    return {**report, "status": "target_met" if halfwidth <= target else "target_not_met",
            "confidence_interval_95": interval, "confidence_halfwidth": halfwidth,
            "interval_samples": blocks * block_size, "interval_center": float(means.mean())}


def _policy(directory: Path) -> dict:
    path = directory / "sampling.toml"
    settings = {}
    if path.is_file():
        with path.open("rb") as stream:
            settings = tomllib.load(stream)
    if set(settings) - {"precision", "metal_cutoffs_nm"}:
        raise ValueError("sampling.toml supports precision and metal_cutoffs_nm")
    custom = settings.get("precision", {})
    cutoffs = settings.get("metal_cutoffs_nm", {})
    if not isinstance(custom, dict) or not isinstance(cutoffs, dict) or set(custom) - _DEFAULT_PRECISION.keys():
        raise ValueError("invalid sampling precision policy")
    precision = {**_DEFAULT_PRECISION, **custom}
    if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
           for value in (*precision.values(), *cutoffs.values())):
        raise ValueError("sampling targets and metal shell cutoffs must be finite and positive")
    if precision["occupancy"] > 1:
        raise ValueError("sampling occupancy target is a fraction between zero and one")
    return {"precision": precision, "metal_cutoffs_nm": cutoffs}


def _request(directory: Path, report: dict) -> dict:
    plan = read_json(directory / "plan.json")
    evidence = report["evidence"]
    inputs = evidence["export_inputs"]
    artifacts = evidence["production_artifacts"]["sha256"]
    engine = report["engine"]
    if engine == "GROMACS":
        trajectories = {"prod.xtc": artifacts["prod.xtc"]}
        production = plan["stages"]["prod"]
        conditions = {name: production.get(name) for name in (
            "dt", "integrator", "tcoupl", "pcoupl", "ref-t", "ref-p", "constraints", "coulombtype",
            "rcoulomb", "rvdw", "rvdw-switch", "vdw-modifier", "DispCorr", "ewald-rtol", "fourierspacing",
        )}
        seed = plan["stages"]["nvt"].get("gen-seed")
    elif engine == "OpenMM":
        trajectories = {name: value for name, value in artifacts.items()
                        if Path(name).suffix == ".dcd" or Path(name).name == "sampling.json"}
        conditions = {name: plan.get(name) for name in ("temperature_k", "pressure_bar", "nonbonded_hamiltonian")}
        seed = plan.get("seed")
    else:
        raise ValueError(f"unsupported sampling precision engine: {engine}")
    mapping = Path(inputs["directory"]) / "topology-ir.json"
    mapping_sha256 = inputs["sha256"]["topology-ir.json"]
    policy = _policy(directory)
    implementation = {name: digest_file(Path(__file__).with_name(name))
                      for name in ("sampling_precision.py", "sampling_geometry.py")}
    identity = {
        "engine": engine, "export_sha256": inputs["sha256"], "conditions": conditions, "policy": policy,
        "nonbonded_hamiltonian": report.get("engine_details", {}).get("nonbonded_hamiltonian"),
    }
    asset = {
        "identity": identity, "trajectories": trajectories, "frames": report["execution"]["trajectory_frames"],
        "seed": seed, "implementation": implementation, "mdtraj": version("mdtraj"),
    }
    return {**asset, "input_sha256": fingerprint(asset), "mapping": str(mapping),
            "mapping_sha256": mapping_sha256, "directory": str(directory)}


def _summary(path: Path, report: dict) -> dict:
    states = Counter(metric["status"] for metric in report["observables"])
    count = sum(states.values())
    status = "no_applicable_observables" if not count else "target_met" if states["target_met"] == count else "needs_more_sampling"
    return {
        "status": status, "report": str(path), "sha256": digest_file(path), "observables": count,
        "precision_states": dict(states),
        "frames_used": report["frames_used"], "frame_stride_ps": report["frame_stride_ps"],
    }


def sampling_precision(directory: Path, report: dict) -> dict:
    """Collect physical observables once per verified atom map, trajectory set, and analysis policy."""
    path = directory / _REPORT
    try:
        request = _request(directory, report)
        if path.is_file() and (directory / "trajectory-qc.json").is_file():
            try:
                prior_qc = read_json(directory / "trajectory-qc.json")
                if prior_qc["sampling_precision"]["sha256"] == digest_file(path):
                    prior = read_json(path)
                    if prior["input_sha256"] == request["input_sha256"]:
                        return _summary(path, prior)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        with TemporaryDirectory(prefix=".sampling-", dir=directory) as work:
            output = Path(work) / "result.json"
            # The native DCD reader writes to stdout. Isolate it from the CLI JSON stream.
            env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1")}
            process = subprocess.run(
                [sys.executable, "-m", "uniprotff.sampling_geometry", str(output)],
                input=json.dumps(request, allow_nan=False), encoding="utf-8", env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False,
            )
            if process.returncode:
                detail = process.stderr.strip().splitlines()[-1:]
                raise RuntimeError(detail[0] if detail else f"sampling worker exited {process.returncode}")
            result = read_json(output)
        write_json(path, result)
        return _summary(path, result)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        return {"status": "unavailable", "reason": str(exc)}


def combine_sampling_replicates(qc_reports: list[dict]) -> dict:
    """Compare independently seeded runs of the same production protocol and atom map."""
    first = Path(qc_reports[0]["run"])
    path = first / "sampling-replicates.json"
    report = {"schema_version": 1, "report": str(path), "runs": [entry["run"] for entry in qc_reports]}
    try:
        if len(qc_reports) < 2:
            raise ValueError("replicate comparison requires at least two runs")
        if any(not entry["passed"] for entry in qc_reports):
            raise ValueError("each replicate must pass production integrity and trajectory QC")
        if len(set(report["runs"])) != len(qc_reports):
            raise ValueError("a run directory was supplied more than once")
        if any(not entry.get("sampling_precision", {}).get("report") for entry in qc_reports):
            raise ValueError("one or more runs do not have observable sampling reports")
        details = []
        for entry in qc_reports:
            summary = entry["sampling_precision"]
            artifact = Path(entry["run"]) / _REPORT
            if Path(summary["report"]) != artifact or summary["sha256"] != digest_file(artifact):
                raise ValueError(f"sampling report hash or location changed: {artifact}")
            details.append(read_json(artifact))
        if len({entry["system_fingerprint"] for entry in details}) != 1:
            raise ValueError("replicates must have the same exported system, production settings, and sampling policy")
        seeds = [entry["seed"] for entry in details]
        if any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("replicates need distinct recorded random seeds")
        if len({entry["coordinate_sha256"] for entry in details}) != len(details):
            raise ValueError("replicate coordinate artifacts are identical")
        metrics = [{row["id"]: row for row in entry["observables"]} for entry in details]
        union = set.union(*(set(measurements) for measurements in metrics))
        series, missing = [], 0
        for key in sorted(union):
            rows = [measurements.get(key) for measurements in metrics]
            prototype = next(row for row in rows if row is not None)
            unobserved = sum(row is None for row in rows)
            if unobserved and prototype["kind"] != "hydrogen_bond_occupancy":
                missing += 1
                continue
            # An absent pair under the identical geometric screen has zero observed occupancy.
            values = np.array([row["mean"] if row is not None else 0.0 for row in rows])
            interval = halfwidth = None
            if len(values) >= 3 and np.any(values != values[0]):
                bounds = (0.0, 1.0) if prototype["unit"] == "fraction" else None
                interval, halfwidth = _confidence_interval(values, bounds)
            series.append({
                "id": key, "kind": prototype["kind"], "unit": prototype["unit"], "replicate_means": values.tolist(),
                "mean": float(values.mean()), "min": float(values.min()), "max": float(values.max()),
                "between_run_standard_deviation": float(values.std(ddof=1)),
                "between_run_confidence_interval_95": interval, "confidence_halfwidth": halfwidth,
                "runs_without_observed_contact": unobserved, "target_halfwidth": prototype["target_halfwidth"],
                "status": "uncertainty_unresolved" if halfwidth is None
                else "target_met" if halfwidth <= prototype["target_halfwidth"] else "target_not_met",
            })
        report.update(status="completed", passed=True, seeds=seeds, observables=series,
                      missing_in_at_least_one_run=missing)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report.update(status="blocked", passed=False, reasons=[str(exc)])
    write_json(path, report)
    return report
