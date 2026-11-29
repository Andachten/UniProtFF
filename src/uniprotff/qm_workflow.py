"""Resumable conformer screening, ORCA optimization, Hessian, ESP and scans."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from .cmap_workflow import (
    cmap_geometry_quality, cmap_repair_seeds, cmap_targets, prepare_cmap_scan,
)
from .conformer_screening import ani2x_off_domain, score_ani2x
from .electronic_state import advise_electronic_state
from .fitting.common import HARTREE_TO_KCAL_MOL
from .orca import (
    MinimumNotFound, OrcaInstallation, OrcaSettings, ScfNotConverged, load_xyz, prepare_job, resolve_orca, run_job,
)
from .qm_artifacts import DihedralScan
from .qm_identity import cluster_atoms
from .slurm import SlurmOptions, SlurmPending
from .storage import artifact_lock, digest_file, fingerprint, read_json, write_json
from .structures import Atom, atomic_numbers


@dataclass(frozen=True)
class QmWorkflowOptions:
    method: str = "B3LYP"
    basis: str | None = "def2-SVP"
    esp_method: str = "HF"
    esp_basis: str | None = "6-31G*"
    native_preoptimization: bool = True
    generated_conformers: int = 0
    keep_conformers: int = 2
    scan_points: int = 12
    esp: bool = True
    nprocs: int = 1
    memory_mib_per_core: int = 512
    seed: int = 7417
    relativistic: str = "auto"
    element_basis: dict[str, str] | None = None
    cmap_points: int | None = None
    screen_metal_spins: bool = True
    mlip_screen: bool = True

    def __post_init__(self) -> None:
        if self.generated_conformers < 0 or self.keep_conformers < 1:
            raise ValueError("conformer counts must be nonnegative with at least one retained conformer")
        if self.scan_points != 0 and self.scan_points < 2:
            raise ValueError("scan points must be zero or at least two")
        if self.cmap_points is not None and (
            type(self.cmap_points) is not int or (self.cmap_points != 0 and self.cmap_points < 4)
        ):
            raise ValueError("CMAP points must be zero, auto, or at least four per axis")
        if not 1 <= self.seed <= 2**31 - 1:
            raise ValueError("conformer random seed is outside the RDKit integer range")


def _workflow_options(
    root: Path, cluster: dict, requested: QmWorkflowOptions | Mapping | None,
) -> QmWorkflowOptions:
    if isinstance(requested, QmWorkflowOptions):
        return requested
    selected = dict(requested or {})
    if "basis" in selected:
        return QmWorkflowOptions(**selected)
    plan = root / "qm-plan.json"
    if plan.is_file():
        selected["basis"] = read_json(plan)["options"]["basis"]
    elif selected.get("relativistic") == "x2c":
        selected["basis"] = "x2c-TZVPall"
    else:
        bonded_metal = any(bond.get("kind") == "coordination" for bond in cluster.get("bonds", ()))
        zeta = "TZVP" if bonded_metal else "SVP"
        diffuse = "D" if cluster["charge"] < 0 else ""
        selected["basis"] = f"def2-{zeta}{diffuse}"
    return QmWorkflowOptions(**selected)


def _compare_metal_spins(
    root: Path,
    cluster: dict,
    options: QmWorkflowOptions,
    multiplicities: list[int],
    executable: Path | OrcaInstallation | None,
    timeout: float | None,
    retries: int,
    slurm: SlurmOptions | None,
) -> dict:
    atoms = cluster_atoms(cluster)
    settings = OrcaSettings(
        cluster["charge"], multiplicities[0], options.method, options.basis,
        "energy", options.nprocs, options.memory_mib_per_core,
        relativistic=options.relativistic, element_basis=options.element_basis,
    )
    fingerprint_key = fingerprint({"cluster": cluster, "settings": asdict(settings)})[:16]
    screening_root = root / "spin-screen" / fingerprint_key
    screening_root.mkdir(parents=True, exist_ok=True)
    source = screening_root / "cluster.json"
    if source.is_file():
        if fingerprint(read_json(source)) != fingerprint(cluster):
            raise ValueError(f"spin screen cluster fingerprint differs in {screening_root}")
    else:
        write_json(source, cluster)
    installation = None
    software = None
    results = []
    for multiplicity in multiplicities:
        job = screening_root / f"m{multiplicity:03d}"
        attempt_settings = replace(settings, multiplicity=multiplicity)
        if not job.exists():
            prepare_job(job, atoms, source, attempt_settings)
        record = {"multiplicity": multiplicity, "job": str(job.relative_to(root))}
        try:
            if installation is None:
                installation = resolve_orca(executable)
                software = installation.software()
            result = run_job(job, installation, timeout=timeout, retries=retries, slurm=slurm)
        except SlurmPending:
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            record.update(status="failed", reason=str(exc))
        else:
            record.update(
                status="converged",
                energy_hartree=result["energy_hartree"],
                spin_diagnostic=result.get("spin_diagnostic"),
                log=_relative_artifact(root, job, result, "job.out"),
                job_manifest_sha256=result["job_sha256"],
                effective_input_sha256=result["artifact_sha256"].get(result["artifacts"].get("job.inp")),
                scf_recovery=result.get("scf_recovery"),
            )
        results.append(record)
    converged = sorted(
        (row for row in results if row["status"] == "converged"),
        key=lambda row: row["energy_hartree"],
    )
    for rank, row in enumerate(converged, start=1):
        row["vertical_energy_rank"] = rank
        row["relative_energy_kcal_mol"] = (
            row["energy_hartree"] - converged[0]["energy_hartree"]
        ) * HARTREE_TO_KCAL_MOL
    return {
        "status": "comparison_complete" if len(converged) == len(results) else "partial",
        "scope": "same geometry and total charge, vertical energies and spin diagnostics",
        "orca_software": software,
        "method": options.method,
        "basis": options.basis,
        "scalar_relativity": settings.relativity(atomic_numbers(atoms)),
        "candidates": results,
    }


def _check_electronic_state(
    root: Path, cluster: dict, options: QmWorkflowOptions, executable: Path | OrcaInstallation | None,
    timeout: float | None, retries: int, slurm: SlurmOptions | None,
) -> dict:
    report = advise_electronic_state(cluster)
    path = root / "qm-electronic-state.json"
    write_json(path, report)
    if report["status"] == "insufficient_evidence":
        if options.screen_metal_spins and report["same_charge_screen_multiplicities"]:
            report["vertical_spin_comparison"] = _compare_metal_spins(
                root, cluster, options, report["same_charge_screen_multiplicities"],
                executable, timeout, retries, slurm,
            )
            write_json(path, report)
        raise ValueError(f"Cannot establish the requested electronic state from the available evidence. See {path}")
    return report


def _apply_positions(atoms: list[Atom], geometry: list[Atom]) -> list[Atom]:
    if [atom.element for atom in geometry] != [atom.element for atom in atoms]:
        raise ValueError("conformer element order differs from the cluster atom mapping")
    return [
        Atom(atom.element, current.position_angstrom, atom.source)
        for atom, current in zip(atoms, geometry, strict=True)
    ]


def _rdkit_conformers(cluster: dict, atoms: list[Atom], options: QmWorkflowOptions) -> list[list[Atom]]:
    if any(bond["kind"] != "covalent" for bond in cluster.get("bonds", ())):
        raise ValueError("provide explicit XYZ conformers for coordination clusters")
    mol = Chem.RWMol()
    for entry in cluster["atoms"]:
        atom = Chem.Atom(entry["element"])
        atom.SetFormalCharge(entry.get("formal_charge") or 0)
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    if Chem.GetFormalCharge(mol) != cluster["charge"]:
        raise ValueError("RDKit conformer generation needs atom formal charges that sum to the cluster charge")
    orders = {1: Chem.BondType.SINGLE, 1.5: Chem.BondType.AROMATIC, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for bond in cluster.get("bonds", ()):
        order = orders.get(bond["order"])
        if order is None:
            raise ValueError(f"RDKit cannot embed bond order {bond['order']}")
        mol.AddBond(*bond["atoms"], order)
    try:
        Chem.SanitizeMol(mol)
    except ValueError as exc:
        raise ValueError("RDKit cannot embed this chemistry. Supply explicit conformers with the mapped atom order") from exc
    start = Chem.Conformer(len(atoms))
    for index, atom in enumerate(atoms):
        start.SetAtomPosition(index, atom.position_angstrom)
    mol.AddConformer(start, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = options.seed
    params.pruneRmsThresh = 0.25
    identifiers = AllChem.EmbedMultipleConfs(mol, options.generated_conformers, params)
    if not identifiers:
        raise RuntimeError("RDKit did not produce any requested conformers")
    return [
        [
            Atom(atom.element, tuple(position), atom.source)
            for atom, position in zip(atoms, mol.GetConformer(identifier).GetPositions(), strict=True)
        ]
        for identifier in identifiers
    ]


def _artifact(job: Path, result: dict, filename: str) -> Path:
    return job / result["artifacts"][filename]


def _relative_artifact(root: Path, job: Path, result: dict, filename: str) -> str:
    return str(_artifact(job, result, filename).relative_to(root))


def _rank_conformers(root: Path, cluster: dict, initial: list, options: QmWorkflowOptions) -> tuple[list, dict]:
    if not options.mlip_screen:
        return initial, {"status": "disabled"}
    reason = ani2x_off_domain(cluster)
    if reason is not None:
        return initial, {"status": "outside_model_domain", "reason": reason}
    eligible = {
        row["id"]: atoms for row, atoms in initial
        if not options.native_preoptimization or "gfn2_energy_hartree" in row
    }
    if len(eligible) < 2:
        return initial, {"status": "insufficient_conformers", "eligible_conformers": len(eligible)}

    path = root / "ani2x-screening.json"
    inputs = fingerprint({key: [asdict(atom) for atom in atoms] for key, atoms in eligible.items()})
    try:
        prior = read_json(path) if path.is_file() else {}
    except ValueError:
        prior = {}
    prior_records = prior.get("conformers", {})
    if (
        prior.get("status") == "evaluated" and prior.get("input_sha256") == inputs
        and isinstance(prior_records, dict) and set(prior_records) == set(eligible)
    ):
        screening = prior
    else:
        try:
            screening = score_ani2x(eligible)
        except Exception as exc:
            screening = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
        screening.update(schema_version=1, input_sha256=inputs)
        write_json(path, screening)
    if screening["status"] != "evaluated":
        return initial, screening

    mlip_order = sorted(
        screening["conformers"], key=lambda key: screening["conformers"][key]["energy_hartree"],
    )
    by_id = {row["id"]: (row, atoms) for row, atoms in initial}
    if options.native_preoptimization:
        native_order = [row["id"] for row, _ in initial if row["id"] in eligible]
        order = list(dict.fromkeys(key for pair in zip(native_order, mlip_order, strict=True) for key in pair))
    else:
        order = mlip_order
    order.extend(key for key in by_id if key not in eligible)
    for index, key in enumerate(mlip_order, start=1):
        by_id[key][0]["mlip_rank"] = index
        by_id[key][0]["mlip"] = screening["conformers"][key]
    return [by_id[key] for key in order], screening


def _certify_cmap(
    root: Path,
    prefix: Path,
    source: Path,
    cluster: dict,
    geometry: list[Atom],
    settings: OrcaSettings,
    run_stage: Callable,
    orca_version: str,
) -> Path:
    surface = read_json(source)
    surface["orca_version"] = orca_version
    reference = [list(atom.position_angstrom) for atom in geometry]
    surface["reference_geometry_angstrom"] = reference
    report = cmap_geometry_quality(cluster, surface)
    bad_points = report["uncovered_points"]
    valid = sorted(set(range(report["grid_points"])) - {point["point_index"] for point in bad_points})
    stage_report = {
        "schema_version": 1,
        "source": str(source.relative_to(root)),
        "source_sha256": digest_file(source),
        "initial_quality": report,
        "repairs": [],
    }
    report_path = prefix.with_name(f"{prefix.name}-quality.json")
    write_json(report_path, stage_report)
    for point in bad_points:
        index = point["point_index"]
        repair = {**point, "attempts": []}
        stage_report["repairs"].append(repair)
        for seed, positions, specification in cmap_repair_seeds(cluster, surface, point, valid):
            work = prefix / "point-repair" / f"cell-{index:04d}-seed-{seed:04d}"
            atoms = [
                Atom(atom.element, tuple(xyz), atom.source)
                for atom, xyz in zip(geometry, positions, strict=True)
            ]
            row = {"seed_index": seed, "job": str(work.relative_to(root))}
            repair["attempts"].append(row)
            try:
                job, result = run_stage(work, atoms, replace(settings, task="cmap-point", scan=specification))
            except SlurmPending:
                raise
            except RuntimeError as exc:
                row.update(status="failed", reason=str(exc))
                continue
            xyz_file = _artifact(job, result, "final.xyz")
            xyz = [list(atom.position_angstrom) for atom in load_xyz(xyz_file)]
            quality = cmap_geometry_quality(cluster, {
                **surface, "phi_degrees": [point["phi_degrees"]], "psi_degrees": [point["psi_degrees"]],
                "geometries_angstrom": [xyz],
            })
            row.update(
                status="evaluated", angle_error_degrees=quality["max_angle_error_degrees"], quality=quality,
                result_sha256=digest_file(job / "result.json"),
                geometry=str(xyz_file.relative_to(root)), geometry_sha256=digest_file(xyz_file),
            )
            if quality["uncovered_points"]:
                continue
            row_index, col_index = divmod(index, len(surface["psi_degrees"]))
            surface["qm_energies_hartree"][row_index][col_index] = result["energy_hartree"]
            surface["geometries_angstrom"][index] = xyz
            repair.update(status="recovered", selected_seed=seed, energy_hartree=result["energy_hartree"])
            valid.append(index)
            break
        else:
            repair["status"] = "uncovered"
        write_json(report_path, stage_report)

    final_quality = cmap_geometry_quality(cluster, surface)
    stage_report["final_quality"] = final_quality
    write_json(report_path, stage_report)
    if final_quality["uncovered_points"]:
        raise ValueError(f"The coupled CMAP grid has unresolved chemical geometry. See {report_path}")
    surface["geometry_quality"] = final_quality
    surface["max_angle_error_degrees"] = final_quality["max_angle_error_degrees"]
    surface["grid_quality_report"] = str(report_path.relative_to(root))
    surface["grid_quality_sha256"] = digest_file(report_path)
    verified = prefix.with_name(f"{prefix.name}-verified.json")
    write_json(verified, surface)
    return verified


def _run_workflow(
    root: Path,
    cluster: dict,
    options: QmWorkflowOptions,
    extra_conformers: Sequence[Path],
    executable: Path | OrcaInstallation | None,
    timeout: float | None,
    retries: int,
    slurm: SlurmOptions | None,
) -> dict[str, object]:
    cluster_path = root / "cluster.json"
    plan = {
        "schema_version": 1,
        "cluster_sha256": fingerprint(cluster),
        "conformers": [
            {"path": str(path.resolve()), "sha256": digest_file(path)}
            for path in extra_conformers
        ],
        "options": asdict(options),
    }
    manifest = root / "qm-plan.json"
    prepared = manifest.is_file()
    installation = None
    previous_software = None
    if prepared:
        previous = read_json(manifest)
        previous_software = previous.pop("orca_software", None)
        previous["options"] = asdict(QmWorkflowOptions(**previous["options"]))
        if previous != plan or fingerprint(read_json(cluster_path)) != plan["cluster_sha256"]:
            raise ValueError("the QM workflow directory contains a different cluster or quantum plan")
        if previous_software is not None:
            installation = resolve_orca(executable, esp=options.esp)
            if previous_software != installation.software(esp=options.esp):
                raise ValueError("the QM workflow uses a different ORCA build. Choose a new output directory")
    electronic_state = _check_electronic_state(root, cluster, options, installation or executable, timeout, retries, slurm)
    installation = installation or resolve_orca(executable, esp=options.esp)
    software = installation.software(esp=options.esp)
    if not prepared:
        write_json(cluster_path, cluster)
        write_json(manifest, {**plan, "orca_software": software})
    atoms = cluster_atoms(cluster)
    geometries = [atoms, *(_apply_positions(atoms, load_xyz(path)) for path in extra_conformers)]
    if options.generated_conformers:
        geometries.extend(_rdkit_conformers(cluster, atoms, options))
    settings = OrcaSettings(
        cluster["charge"], cluster["multiplicity"], options.method,
        options.basis, "opt-freq", options.nprocs, options.memory_mib_per_core,
        relativistic=options.relativistic, element_basis=options.element_basis,
    )

    numbers = atomic_numbers(atoms)
    relativity = settings.relativity(numbers)
    native_screen = options.native_preoptimization and max(numbers) <= 86

    def run_stage(job: Path, geometry: list[Atom], task: OrcaSettings) -> tuple[Path, dict]:
        geometry_hash = fingerprint([asdict(atom) for atom in geometry])
        state = read_json(job / "job.json") if job.exists() else None
        if state is not None and (
            state.get("geometry_sha256") != geometry_hash
            or (task.task == "esp" and "cluster_binding" not in state)
        ):
            # Reuse the prior optimization but keep its historical ESP job intact.
            suffix = "-bound" if task.task == "esp" else ""
            job = job.with_name(f"{job.name}-{geometry_hash[:16]}{suffix}")
            state = read_json(job / "job.json") if job.exists() else None
        if state is None:
            prepare_job(job, geometry, cluster_path, task)
        else:
            stored = asdict(OrcaSettings(**state["settings"]))
            if task.method == "Native-GFN2-xTB" and "relativistic" not in state["settings"]:
                stored["relativistic"] = task.relativistic
            if fingerprint(stored) != fingerprint(asdict(task)) or state.get("geometry_sha256") != geometry_hash:
                raise ValueError(f"changed inputs for prepared stage {job}")
        return job, run_job(job, installation, timeout=timeout, retries=retries, slurm=slurm)

    initial = []
    for index, geometry in enumerate(geometries, start=1):
        name = f"{index:04d}"
        record = {"id": name}
        if native_screen:
            stage = root / "conformers" / name / "gfn2"
            task = replace(
                settings, method="Native-GFN2-xTB", basis=None, task="opt",
                relativistic="none" if max(numbers) >= 37 else "auto", element_basis=None,
            )
            try:
                stage, result = run_stage(stage, geometry, task)
            except SlurmPending:
                raise
            except RuntimeError as exc:
                record["gfn2_failure"] = str(exc)
            else:
                record["gfn2_energy_hartree"] = result["energy_hartree"]
                record["geometry"] = _relative_artifact(root, stage, result, "final.xyz")
                geometry = _apply_positions(atoms, load_xyz(_artifact(stage, result, "final.xyz")))
        initial.append((record, geometry))
    if native_screen:
        initial.sort(key=lambda item: item[0].get("gfn2_energy_hartree", float("inf")))
    initial, mlip = _rank_conformers(root, cluster, initial, options)

    profiles = []
    rejected = []
    for initial_record, geometry in initial:
        if len(profiles) == options.keep_conformers:
            break
        name = initial_record["id"]
        conformer_root = root / "conformers" / name
        optimized_job = conformer_root / "opt-freq"
        try:
            optimized_job, result = run_stage(optimized_job, geometry, settings)
        except (MinimumNotFound, ScfNotConverged) as exc:
            rejected.append({"id": name, "stage": "opt-freq", "reason": str(exc)})
            continue
        optimized = _apply_positions(atoms, load_xyz(_artifact(optimized_job, result, "final.xyz")))
        profile = {
            "id": name,
            "energy_hartree": result["energy_hartree"],
            "geometry": _relative_artifact(root, optimized_job, result, "final.xyz"),
            "hessian": _relative_artifact(root, optimized_job, result, "job.hess"),
            "vibrations": result["vibrations"],
            "spin_diagnostic": result.get("spin_diagnostic"),
            "scf_recovery": result.get("scf_recovery"),
            "scans": [],
        }
        if options.esp:
            esp_job = conformer_root / "esp"
            task = replace(settings, method=options.esp_method, basis=options.esp_basis, task="esp")
            if relativity["mode"] != "none" and (options.esp_method, options.esp_basis) == ("HF", "6-31G*"):
                task = replace(settings, task="esp")
            esp_job, esp_result = run_stage(esp_job, optimized, task)
            profile["esp"] = _relative_artifact(root, esp_job, esp_result, "esp.json")
        if options.scan_points:
            angles = tuple(map(float, np.linspace(-180.0, 180.0, options.scan_points, endpoint=False)))
            for torsion_number, indices in enumerate(cluster.get("torsions", ()), start=1):
                scan_job = conformer_root / f"scan-{torsion_number:03d}"
                specification = DihedralScan(tuple(indices), angles)
                task = replace(settings, task="scan", scan=specification)
                scan_job, scan_result = run_stage(scan_job, optimized, task)
                profile["scans"].append(_relative_artifact(root, scan_job, scan_result, "scan.json"))
        profiles.append(profile)
    if not profiles:
        path = root / "qm-validation.json"
        write_json(path, {"schema_version": 1, "status": "no_verified_minimum", "rejected_conformers": rejected})
        raise MinimumNotFound(f"No conformer passed the ORCA minimum check. See {path}")
    best = min(profiles, key=lambda profile: profile["energy_hartree"])
    grid_points, backbone_targets, cmap_reason = cmap_targets(cluster, options.cmap_points)
    cmap_surfaces = []
    cmap_holdouts = {}
    if backbone_targets:
        from .cmap_validation import run_cmap_holdout

        geometry = _apply_positions(atoms, load_xyz(root / best["geometry"]))
        for number, target in enumerate(backbone_targets, start=1):
            specification = prepare_cmap_scan(cluster, target, geometry, grid_points)
            task = replace(settings, task="cmap-scan", scan=specification)
            prefix = root / "conformers" / best["id"] / f"cmap-{number:03d}"
            job, result = run_stage(prefix, geometry, task)
            verified = _certify_cmap(
                root, job, _artifact(job, result, "cmap.json"), cluster, geometry, settings, run_stage, result["orca_version"],
            )
            independent = run_cmap_holdout(
                root, job / "independent-holdout", cluster, read_json(verified), geometry, settings, run_stage,
            )
            relative = str(verified.relative_to(root))
            cmap_surfaces.append(relative)
            cmap_holdouts[relative] = str(independent.relative_to(root))
    report = {
        "schema_version": 1,
        "orca_software": software,
        "relativity": relativity,
        "electronic_state": electronic_state,
        "rejected_conformers": rejected,
        "screening_method": "ORCA native GFN2-xTB" if any(
            "gfn2_energy_hartree" in row for row, _ in initial
        ) else None,
        "screening_skipped_reason": "element beyond the native GFN2-xTB range" if options.native_preoptimization and not native_screen else None,
        "conformers_screened": [record for record, _ in initial],
        "mlip_screening": mlip,
        "conformers": profiles,
        "lowest_energy_conformer": best["id"],
        "cmap_surfaces": cmap_surfaces,
        "cmap_holdouts": cmap_holdouts,
        "cmap_grid": {"points_per_axis": grid_points, "reason": cmap_reason},
    }
    installation.software(esp=options.esp)
    if prepared and previous_software is None:
        write_json(manifest, {**plan, "orca_software": software})
    write_json(root / "qm-result.json", report)
    return report


def run_qm_workflow(
    cluster: dict,
    output_dir: Path,
    executable: Path | OrcaInstallation | None,
    *,
    options: QmWorkflowOptions | Mapping | None = None,
    extra_conformers: Sequence[Path] = (),
    timeout: float | None = None,
    retries: int = 0,
    slurm: SlurmOptions | None = None,
) -> dict[str, object]:
    if cluster.get("schema_version") != 1:
        raise ValueError("unsupported cluster schema")
    root = output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with artifact_lock(root / "qm-workflow.lock", RuntimeError(f"a QM workflow is already running in {root}")):
        chosen = _workflow_options(root, cluster, options)
        return _run_workflow(root, cluster, chosen, extra_conformers, executable, timeout, retries, slurm)
