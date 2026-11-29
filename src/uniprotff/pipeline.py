"""Integrated structure-to-parameters-to-validated-topology workflow."""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from openmm import app

from . import topology
from .chemistry import analyze_structure
from .cluster import build_cluster
from .components import effective_ccd_path
from .fitting import fit_cluster
from .orca import resolve_orca
from .qm_workflow import QmWorkflowOptions, run_qm_workflow
from .quality import evaluate_mm_surface, run_quality_control
from .slurm import SlurmOptions
from .storage import artifact_lock, artifact_digests, digest_file, fingerprint, read_json, write_json


def config_path(base: Path, value: str | Path) -> Path:
    return (base / Path(value).expanduser()).resolve(strict=True)


def read_config(path: Path | None) -> dict:
    if path is None:
        return {}
    with path.open("rb") as stream:
        return tomllib.load(stream)


def validate_and_export(
    assembled: topology.TopologyIR,
    output_dir: Path,
    *,
    formats: Sequence[str] = ("amber", "gromacs", "openmm"),
    quality_options: dict | None = None,
    cluster: dict | None = None,
    scans: Sequence[dict] = (),
    surface_topology: topology.TopologyIR | None = None,
    energy_parity: bool = False,
) -> dict[str, object]:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with artifact_lock(output_dir / "validation.lock", RuntimeError(f"a topology validation is already running in {output_dir}")):
        validation_dir = output_dir
        if any((output_dir / name).exists() for name in ("qc", "exports")):
            attempts = output_dir / "validation-attempts"
            attempts.mkdir(exist_ok=True)
            validation_dir = Path(mkdtemp(prefix="attempt-", dir=attempts))
        qc_dir = validation_dir / "qc"
        export_dir = validation_dir / "exports"
        quality = run_quality_control(
            assembled, qc_dir,
            cluster=cluster, scans=scans, surface_topology=surface_topology,
            **(quality_options or {}),
        )
        report = {
            "schema_version": 1,
            "passed": quality["passed"],
            "forcefield": assembled.forcefield,
            "water_model": assembled.provenance["water_model"],
            "quality_report": str((qc_dir / "qc-report.json").relative_to(output_dir)),
            "quality_report_sha256": digest_file(qc_dir / "qc-report.json"),
        }
        if quality["passed"]:
            coordinates = qc_dir / quality["artifacts"]["equilibrated"]
            accepted = topology.with_positions(assembled, app.PDBxFile(str(coordinates)).positions)
            report["exports"] = export = topology.export_topology(accepted, export_dir, formats=formats)
            export["directory"] = str(export_dir.relative_to(output_dir))
            if energy_parity:
                from .energy_parity import run_energy_parity

                result = run_energy_parity(export_dir, validation_dir / "energy-parity")
                evidence = Path(result["report"])
                report["energy_parity"] = {
                    "status": result["status"], "report": str(evidence.relative_to(output_dir)),
                    "sha256": digest_file(evidence),
                }
                report["passed"] = result["passed"]
        write_json(output_dir / "simulation-report.json", report)
        return report


def _reference(
    parent: topology.TopologyIR, cluster: dict, user_reference: dict
) -> dict[str, Any]:
    native = topology.extract_reference_parameters(parent, cluster)
    nonbonded = {idx: {"atom": idx, **values} for idx, values in native.items()}
    for entry in user_reference.get("nonbonded", []):
        nonbonded[entry["atom"]] = entry
    fixed = set(cluster.get("fit_targets", {}).get("backbone_anchors", ()))
    fixed.update(index for index, atom in enumerate(cluster["atoms"]) if atom.get("role") == "environment")
    anchors = {str(idx): entry["charge_e"] for idx, entry in native.items() if idx in fixed}
    anchors.update({str(idx): charge for idx, charge in user_reference.get("anchor_charges_e", {}).items()})
    return {
        "forcefield": parent.forcefield,
        "water_model": parent.provenance["water_model"],
        "source": parent.provenance["forcefield_xml"],
        **user_reference,
        "anchor_charges_e": anchors,
        "nonbonded": list(nonbonded.values()),
    }


def _missing_cmap_holdout() -> dict:
    return {
        "status": "insufficient_evidence", "decision": "retain_parent",
        "reason": "the supplied CMAP has no independent same-level ORCA observations",
    }


def _fit_workflow(
    root: Path,
    cluster: dict,
    qm_result: dict,
    parent: topology.TopologyIR,
    reference: dict,
    templates: Sequence[Path],
    cmap_paths: Sequence[Path],
    scope: str,
) -> tuple[dict, list[dict], topology.TopologyIR | None]:
    qm_root = root / "qm"
    fit_root = root / "fit"
    fit_root.mkdir(exist_ok=True)
    best = next(row for row in qm_result["conformers"] if row["id"] == qm_result["lowest_energy_conformer"])
    esp_paths = [qm_root / row["esp"] for row in qm_result["conformers"] if "esp" in row]
    common = dict(
        forcefield=parent.forcefield,
        hessian_path=qm_root / best["hessian"],
        esp_paths=esp_paths,
        reference=reference,
    )
    base_patch = fit_cluster(cluster, **common)
    write_json(fit_root / "reference.json", {"schema_version": 1, **reference})
    paths = [qm_root / path for row in qm_result["conformers"] for path in row["scans"]]
    raw_scans = [read_json(path) for path in paths]
    if scope not in ("cluster", "embedded"):
        raise ValueError("surface_scope must be cluster or embedded")

    def mm_model(patch: dict) -> topology.TopologyIR:
        if scope == "cluster":
            return topology.assemble_capped_cluster_topology(
                cluster, forcefield=parent.forcefield, parameters=patch, template_files=templates,
            )
        return topology.assemble_topology(
            Path(parent.provenance["source"]),
            forcefield=parent.forcefield, cluster=cluster, parameters=patch, template_files=templates,
            ph=cluster.get("ph", 7.0), model_number=cluster["model"],
        )

    baseline = mm_model(base_patch) if raw_scans else None
    scans = []
    for index, scan in enumerate(raw_scans, start=1):
        energies = evaluate_mm_surface(baseline, scan, cluster=cluster, exclude_fitted_torsion=True)
        matched = {
            **scan,
            "mm_energies_kcal_mol": energies,
            "baseline_source": f"{parent.forcefield} {scope} MM model with the fitted proper torsion excluded",
        }
        write_json(fit_root / f"scan-baseline-{index:04d}.json", matched)
        scans.append(matched)
    parameters = fit_cluster(cluster, **common, scan_paths=scans) if scans else base_patch
    matched_cmaps, automatic_cmaps = [], []
    cmap_evidence = []
    external_artifacts = []
    for path in cmap_paths:
        surface = read_json(path, versioned=False)
        surface.setdefault("source", str(path))
        matched_cmaps.append(surface)
        evidence = surface.get("holdout")
        cmap_evidence.append((evidence, path.parent))
        if evidence is not None:
            if not isinstance(evidence, dict) or not isinstance(evidence.get("points"), list):
                raise ValueError("an imported CMAP holdout needs its original observation records")
            external_artifacts.append({
                "root": str(path.parent),
                "sha256": {name: digest for row in evidence["points"] if row.get("status") == "accepted"
                           for name, digest in row["artifact_sha256"].items()},
            })
    if not matched_cmaps and qm_result.get("cmap_surfaces"):
        from .cmap_workflow import match_cmap_surface

        with_torsions = mm_model(parameters)
        for index, path in enumerate(qm_result["cmap_surfaces"], start=1):
            surface = match_cmap_surface(with_torsions, read_json(qm_root / path), cluster=cluster)
            relative = Path("fit") / f"cmap-baseline-{index:04d}.json"
            write_json(root / relative, surface)
            matched_cmaps.append(surface)
            automatic_cmaps.append(str(relative))
            evidence_path = qm_result.get("cmap_holdouts", {}).get(path)
            cmap_evidence.append((read_json(qm_root / evidence_path) if evidence_path else None, qm_root))
    if matched_cmaps:
        from .cmap_validation import assess_cmap_patch
        from .observables import assess_experimental_observables

        candidate = fit_cluster(cluster, **common, scan_paths=scans, cmap_paths=matched_cmaps)
        candidate_path = fit_root / "cmap-candidate.json"
        write_json(candidate_path, candidate)
        assessments = []
        if any(evidence is not None for evidence, _ in cmap_evidence):
            native_model = mm_model(parameters)
            candidate_model = mm_model(candidate)
            for surface, (evidence, evidence_root) in zip(matched_cmaps, cmap_evidence, strict=True):
                if evidence is None:
                    assessments.append(_missing_cmap_holdout())
                    continue
                assessments.append(assess_cmap_patch(
                    native_model, candidate_model, cluster, surface, evidence, artifact_root=evidence_root,
                ))
        else:
            assessments = [_missing_cmap_holdout() for _ in matched_cmaps]
        experiment = assess_experimental_observables(reference.get("validation_observables", []))
        adopt = (
            all(row["decision"] == "adopt_candidate" for row in assessments)
            and not experiment["candidate_conflicts_with_experiment"]
        )
        selection_report = fit_root / "cmap-validation.json"
        write_json(selection_report, {
            "schema_version": 1, "forcefield": parent.forcefield, "water_model": parent.provenance["water_model"],
            "surface_scope": scope, "comparison": "native and candidate CMAP on the same independently fitted background",
            "decision": "adopt_candidate" if adopt else "retain_parent",
            "candidate": str(candidate_path.relative_to(root)), "candidate_sha256": digest_file(candidate_path),
            "surfaces": assessments, "experiment": experiment, "external_artifacts": external_artifacts,
        })
        if adopt:
            parameters = candidate
        parameters["provenance"]["cmap_validation"] = str(selection_report.relative_to(root))
        if automatic_cmaps:
            parameters["provenance"]["automatic_cmap"] = automatic_cmaps
    parameters["provenance"]["qm_workflow"] = "qm/qm-result.json"
    parameters["provenance"]["surface_scope"] = scope if scans or matched_cmaps else None
    write_json(fit_root / "parameters.json", parameters)
    write_json(fit_root / "fit-diagnostic.json", {"schema_version": 1, **parameters["diagnostics"]["quality"]})
    return parameters, scans, (mm_model(parameters) if scans else None)


def _implementation_sha256() -> str:
    package = Path(__file__).parent
    files = [*package.glob("*.py"), *(package / "fitting").glob("*.py")]
    return fingerprint({str(path.relative_to(package)): digest_file(path) for path in files})


def _pipeline_digests(root: Path, report: dict) -> dict[str, str]:
    exports = report["exports"]
    export_dir = Path(exports["directory"])
    files = [export_dir / name for name in exports["artifact_sha256"]]
    files.append(export_dir / "export-report.json")
    files.extend(Path(report[key]) for key in ("structure", "cluster", "qm", "fit", "quality_report"))
    qm_path = Path(report["qm"])
    qm_result = read_json(root / qm_path)
    for profile in qm_result["conformers"]:
        files.extend(qm_path.parent / profile[key] for key in ("geometry", "hessian", "esp") if key in profile)
        files.extend(qm_path.parent / path for path in profile["scans"])
    files.extend(qm_path.parent / path for path in qm_result.get("cmap_surfaces", ()))
    for relative in qm_result.get("cmap_holdouts", {}).values():
        holdout_path = qm_path.parent / relative
        files.append(holdout_path)
        for point in read_json(root / holdout_path)["points"]:
            files.extend(qm_path.parent / name for name in point.get("artifact_sha256", ()))
    provenance = read_json(root / report["fit"])["provenance"]
    files.extend(Path(path) for path in provenance.get("automatic_cmap", ()))
    if validation_path := provenance.get("cmap_validation"):
        files.append(Path(validation_path))
        validation = read_json(root / validation_path)
        files.append(Path(validation["candidate"]))
        for record in validation["external_artifacts"]:
            if artifact_digests(Path(record["root"]), record["sha256"]) != record["sha256"]:
                raise ValueError("independent external CMAP evidence changed")
    if "fit_diagnostic" in report:
        files.append(Path(report["fit_diagnostic"]))
    return artifact_digests(root, files)


def _ccd_signature(path: Path | None) -> dict:
    if path is None:
        return {"path": None, "kind": "embedded_and_builtin", "sha256": {}}
    if path.is_file():
        return {"path": str(path), "kind": "file", "sha256": {path.name: digest_file(path)}}
    if not path.is_dir():
        raise ValueError(f"CCD file or directory missing at {path}")
    # ComponentLibrary supports a flat directory and a one-character shard.
    # Iterating explicit shards also accounts for symlinked shard directories.
    shards = [child for child in path.iterdir() if len(child.name) == 1 and child.is_dir()]
    files = sorted(file for directory in (path, *shards) for file in directory.glob("*.cif") if file.is_file())
    return {
        "path": str(path), "kind": "directory",
        "sha256": {file.relative_to(path).as_posix(): digest_file(file) for file in files},
    }


def _assert_ccd_unchanged(explicit: Path | None, expected: dict) -> None:
    if _ccd_signature(effective_ccd_path(explicit)) != expected:
        raise ValueError("the pipeline CCD source or content changed. Choose a new output directory")


def _completed_pipeline(root: Path, implementation: str, software: dict, plan_sha256: str) -> dict | None:
    path = root / "pipeline-report.json"
    if not path.is_file():
        return None
    try:
        report = read_json(path)
        if (
            not report.get("passed")
            or report.get("implementation_sha256") != implementation
            or report.get("orca_software") != software
            or report.get("input_plan_sha256") != plan_sha256
        ):
            return None
        if _pipeline_digests(root, report) == report.get("artifact_sha256"):
            return report
    except (KeyError, OSError, TypeError, ValueError):
        pass
    return None


def _pipeline(
    config_file: Path,
    root: Path,
    *,
    executable: Path | None,
    timeout: float | None,
    retries: int,
    slurm: SlurmOptions | None,
) -> dict[str, object]:
    config = read_config(config_file)
    at = config_file.resolve().parent
    if "source" not in config:
        raise ValueError("pipeline configuration requires a source PDB/mmCIF file")
    source = config_path(at, config["source"])
    selection = dict(config.get("selection", {}))
    if "chain_name" not in selection or "seqid" not in selection:
        raise ValueError("[selection] requires chain_name and seqid")
    family = topology.normalize_forcefield(config.get("forcefield", "ff19sb"))
    template_files = [config_path(at, value) for value in config.get("template_files", ())]
    extra_conformers = [config_path(at, value) for value in config.get("conformers", ())]
    cmap_paths = [config_path(at, value) for value in config.get("cmap_surfaces", ())]
    inputs = [source, *template_files, *extra_conformers, *cmap_paths]
    implicit_option = selection.pop("ccd_path", None)
    legacy_explicit_ccd = "ccd" in selection
    ccd_option = selection.pop("ccd", implicit_option)
    explicit_ccd = config_path(at, ccd_option) if ccd_option is not None else None
    ccd = effective_ccd_path(explicit_ccd)
    ccd_signature = _ccd_signature(ccd)
    selection["ccd_path"] = ccd
    if "overrides" in selection:
        override_path = config_path(at, selection["overrides"])
        selection["overrides"] = read_json(override_path, versioned=False)
        inputs.append(override_path)
    user_reference = {}
    if "reference" in config:
        reference_path = config_path(at, config["reference"])
        user_reference = read_json(reference_path, versioned=False)
        inputs.append(reference_path)

    quantum = dict(config.get("quantum", {}))
    if cmap_paths:
        quantum.setdefault("cmap_points", 0)
    if family == "charmm36m":
        quantum.setdefault("esp", "esp_scale" in user_reference or bool(user_reference.get("water_targets")))
        quantum.setdefault("esp_method", quantum.get("method", QmWorkflowOptions.method))
        quantum.setdefault("esp_basis", quantum.get("basis", QmWorkflowOptions.basis))
    esp = quantum.get("esp", QmWorkflowOptions.esp)
    plan = {
        "schema_version": 1,
        "config_sha256": digest_file(config_file),
        "input_sha256": {str(path): digest_file(path) for path in inputs},
        "ccd": ccd_signature,
    }
    plan_sha256 = fingerprint(plan)
    plan_file = root / "pipeline-plan.json"
    previous_software = None
    legacy_ccd = False
    if plan_file.is_file():
        previous = read_json(plan_file)
        previous_software = previous.pop("orca_software", None)
        legacy_ccd = "ccd" not in previous
        if legacy_ccd:
            # Interpret historical explicit CCD inputs using their original layout.
            # Old completed reports must be rebuilt before they can be reused.
            old_inputs = dict(plan["input_sha256"])
            if legacy_explicit_ccd and explicit_ccd is not None:
                files = sorted(explicit_ccd.glob("**/*.cif")) if explicit_ccd.is_dir() else [explicit_ccd]
                old_inputs.update({str(file): digest_file(file) for file in files})
            expected = {key: value for key, value in plan.items() if key != "ccd"}
            expected["input_sha256"] = old_inputs
        else:
            if previous["ccd"] != ccd_signature:
                raise ValueError("the pipeline CCD source or content changed. Choose a new output directory")
            expected = plan
        if previous != expected:
            raise ValueError("pipeline inputs changed. Choose a new output directory")
    installation = resolve_orca(executable, esp=esp)
    software = installation.software(esp=esp)
    if previous_software is not None and previous_software != software:
        raise ValueError("the pipeline uses a different ORCA build. Choose a new output directory")
    if not plan_file.is_file():
        write_json(plan_file, {**plan, "orca_software": software})
    implementation = _implementation_sha256()
    completed = None if legacy_ccd else _completed_pipeline(root, implementation, software, plan_sha256)
    if completed is not None:
        _assert_ccd_unchanged(explicit_ccd, ccd_signature)
        installation.software(esp=esp)
        if previous_software is None:
            write_json(plan_file, {**plan, "orca_software": software})
        return {**completed, "reused": True}

    model_number = selection.get("model_number", 1)
    analysis = analyze_structure(
        source,
        model_number=model_number,
        altloc=selection.get("altloc"),
        ccd_path=selection.get("ccd_path"),
        overrides=selection.get("overrides"),
    )
    write_json(root / "structure-analysis.json", {"schema_version": 1, **analysis})
    topology_options = dict(config.get("topology", {}))
    method = topology_options.pop("protonation_method", selection.get("protonation_method", "auto"))
    if selection.setdefault("protonation_method", method) != method:
        raise ValueError("the pipeline selection and topology specify different protonation methods")
    cluster = build_cluster(source, **selection)
    _assert_ccd_unchanged(explicit_ccd, ccd_signature)
    write_json(root / "cluster.json", cluster)
    topology_options.setdefault("solvent_padding_nm", 1.1)
    topology_options.setdefault("ionic_strength_molar", 0.15 if topology_options["solvent_padding_nm"] else 0.0)
    if config.get("vacuum", False):
        topology_options.update(solvent_padding_nm=None, ionic_strength_molar=0.0)
    common = dict(
        forcefield=family, cluster=cluster, template_files=template_files,
        ph=selection.get("ph", 7.0), model_number=model_number, protonation_method=method,
        add_hydrogens=topology_options.pop("add_hydrogens", True),
    )
    parent = topology.assemble_topology(source, **common)
    reference = _reference(parent, cluster, user_reference)
    qm_result = run_qm_workflow(
        cluster, root / "qm", installation,
        options=quantum, extra_conformers=extra_conformers,
        timeout=timeout, retries=retries, slurm=slurm,
    )
    parameters, scans, surface = _fit_workflow(
        root, cluster, qm_result, parent, reference, template_files, cmap_paths,
        config.get("surface_scope", "cluster"),
    )
    final = topology.assemble_topology(source, parameters=parameters, **common, **topology_options)
    simulation = validate_and_export(
        final, root, formats=config.get("formats", ("amber", "gromacs", "openmm")),
        quality_options=config.get("quality"), cluster=cluster, scans=scans, surface_topology=surface,
    )
    report = {
        **simulation,
        "structure": "structure-analysis.json",
        "cluster": "cluster.json",
        "qm": "qm/qm-result.json",
        "fit": "fit/parameters.json",
        "fit_diagnostic": "fit/fit-diagnostic.json",
        "implementation_sha256": implementation,
        "input_plan_sha256": plan_sha256,
        "ccd": ccd_signature,
        "orca_software": software,
    }
    if report["passed"]:
        report["artifact_sha256"] = _pipeline_digests(root, report)
    _assert_ccd_unchanged(explicit_ccd, ccd_signature)
    installation.software(esp=esp)
    if previous_software is None or legacy_ccd:
        write_json(plan_file, {**plan, "orca_software": software})
    write_json(root / "pipeline-report.json", report)
    return report


def run_pipeline(
    config_file: Path,
    output_dir: Path,
    *,
    executable: Path | None,
    timeout: float | None = None,
    retries: int = 0,
    slurm: SlurmOptions | None = None,
) -> dict[str, object]:
    root = output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with artifact_lock(root / "pipeline.lock", RuntimeError(f"a pipeline is already running in {root}")):
        return _pipeline(config_file, root, executable=executable, timeout=timeout, retries=retries, slurm=slurm)
