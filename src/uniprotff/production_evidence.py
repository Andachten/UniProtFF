"""Reports and file integrity checks shared by production engines."""

from __future__ import annotations

import os
import re
from pathlib import Path

from .storage import artifact_digests, read_json, write_json


def trajectory_report(directory: Path, engine: str) -> dict:
    return {
        "schema_version": 1, "engine": engine, "run": str(directory),
        "report": str(directory / "trajectory-qc.json"),
        "status": "blocked", "passed": False, "reasons": [], "checks": {},
        "execution": {"status": "unverified"}, "evidence": {"status": "unverified"},
    }


def inspect_artifacts(directory: Path, names, expected: dict | None = None) -> dict:
    expected = expected or {}
    actual, missing, changed = {}, [], []
    for name in sorted(set(names)):
        try:
            actual.update(artifact_digests(directory, [name]))
        except (OSError, ValueError):
            missing.append(name)
        else:
            if name in expected and actual[name] != expected[name]:
                changed.append(name)
    return {
        "status": "failed" if changed else "incomplete" if missing else "verified",
        "directory": str(directory), "sha256": actual, "missing_files": missing, "changed_files": changed,
    }


def valid_digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def summarize_evidence(report: dict, **groups: dict) -> None:
    states = {check["status"] for check in groups.values()}
    status = "failed" if "failed" in states else "incomplete" if states - {"verified"} else "verified"
    report["evidence"] = {"status": status, **groups}
    for check in groups.values():
        if reason := check.get("reason"):
            report["reasons"].append(reason)
        location = check.get("directory")
        if names := check.get("missing_files"):
            report["reasons"].append(f"missing or empty required artifacts in {location}: {', '.join(names)}")
        if names := check.get("changed_files"):
            report["reasons"].append(f"artifact SHA-256 differs from the recorded value in {location}: {', '.join(names)}")


def finish_trajectory_qc(directory: Path, report: dict, *, checked: bool = False, issues: list[str]) -> None:
    evidence = report["evidence"]["status"]
    report["reasons"].extend(issues)
    if issues or evidence == "failed":
        report["status"] = "failed"
    elif checked and evidence == "verified" and report["execution"]["status"] == "completed":
        report.update(status="passed", passed=True)
    report["ten_ns_accepted"] = report["passed"] and report["execution"]["elapsed_ns"] >= 10.0
    if report["passed"]:
        from .sampling_precision import sampling_precision

        report["sampling_precision"] = sampling_precision(directory, report)
    else:
        report["sampling_precision"] = {"status": "not_assessed", "reason": "production evidence or physical QC is incomplete"}
    write_json(directory / "trajectory-qc.json", report)


def acceptance_fields(report: dict) -> dict:
    return {
        **{key: report[key] for key in ("engine", "status", "passed", "execution", "evidence", "ten_ns_accepted")},
        "trajectory_qc": {key: report[key] for key in ("report", "status", "passed", "reasons", "sampling_precision")
                          if key in report},
    }


def write_production_status(directory: Path, report: dict, **process: object) -> None:
    path = directory / "status.json"
    if not process and path.is_file():
        try:
            prior = read_json(path)
            process = {key: prior[key] for key in ("pid", "gpu", "threads") if key in prior}
        except (OSError, ValueError):
            pass
    status = {"schema_version": 1, **process, **acceptance_fields(report), "phase": "prod"}
    if report["passed"]:
        status["status"] = "completed"
    if "elapsed_ns" in report["execution"]:
        status["elapsed_ns"] = report["execution"]["elapsed_ns"]
    write_json(path, status)


def export_location(exports: Path, directory: Path) -> str:
    try:
        return os.path.relpath(exports, directory)
    except ValueError:
        return str(exports)


def locate_exports(directory: Path, location: str | None) -> Path:
    """Resolve current plans and builds moved from a legacy absolute-path plan."""
    if location is not None:
        if not isinstance(location, str) or not location.strip():
            raise ValueError("invalid export directory in production plan")
        path = Path(location)
        if not path.is_absolute():
            return (directory / path).resolve()
        if path.is_relative_to(directory.parent):
            return path
    build = directory.parent
    build_report = build / "simulation-report.json"
    if build_report.is_file():
        exports = (build / read_json(build_report)["exports"]["directory"]).resolve()
        if not exports.is_relative_to(build):
            raise ValueError(f"export directory is outside the build: {build_report}")
        return exports
    if (build / "export-report.json").is_file():
        return build
    sibling = build / "exports"
    # A copied default layout must carry the exports associated with that build.
    # Other legacy output layouts may intentionally point to separate exports.
    if sibling.is_dir() or location is None or (directory.name == "md" and path.name == "exports"):
        return sibling
    return path
