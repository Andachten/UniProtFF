"""Checkpointed OpenMM production for Hamiltonians needing a native XML engine."""

from __future__ import annotations

import os
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import openmm as mm
from openmm import app, unit

from .production_evidence import (
    acceptance_fields, export_location, finish_trajectory_qc, inspect_artifacts, locate_exports,
    summarize_evidence, trajectory_report, valid_digest, write_production_status,
)
from .production_hamiltonian import configure_openmm_charmm, describe_openmm_charmm
from .storage import artifact_digests, artifact_lock, fingerprint, read_json, write_json
from .topology import normalize_forcefield

_TIMESTEP_PS = 0.002
_FRAME_INTERVAL_PS = 10
_SEGMENT_PS = 250
_TEMPERATURE_K = 300
_PRESSURE_BAR = 1


def _platform(gpu: int | None, threads: int):
    names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    if gpu is None:
        return mm.Platform.getPlatformByName("CPU"), {"Threads": str(threads)}
    for candidate in ("CUDA", "OpenCL"):
        if candidate in names:
            return mm.Platform.getPlatformByName(candidate), {"DeviceIndex": str(gpu)}
    raise ValueError("OpenMM has no CUDA or OpenCL platform for --gpu")


def _constraints(system, topology, mapping):
    assigned = {tuple(sorted(system.getConstraintParameters(i)[:2])) for i in range(system.getNumConstraints())}
    atoms = list(topology.atoms())
    for bond in mapping["bonds"]:
        first, second = sorted(bond["atoms"])
        if (first, second) not in assigned and any(atoms[i].element == app.element.hydrogen for i in (first, second)):
            system.addConstraint(first, second, bond["length_angstrom"] * unit.angstrom)


def _water_oxygens(topology):
    return [atom.index for atom in topology.atoms()
            if atom.residue.name in {"HOH", "WAT", "SOL"} and atom.element == app.element.oxygen]


def _metal_sites(mapping):
    return [row["atom_index"] for row in mapping["provenance"].get("metal_sites", [])]


def _samples(simulation, topology, until, stride, degrees, sites, destination):
    rows = []
    start = simulation.currentStep
    next_frame = (start // stride + 1) * stride
    oxygen = _water_oxygens(topology)
    with (destination / "trajectory.dcd").open("wb") as stream:
        writer = app.DCDFile(stream, topology, _TIMESTEP_PS * unit.picosecond,
                             firstStep=min(next_frame, until), interval=min(stride, until - start))
        while simulation.currentStep < until:
            step = min(next_frame, until)
            simulation.step(step - simulation.currentStep)
            state = simulation.context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=True)
            xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
            potential = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            kinetic = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
            volume = float(np.linalg.det(box))
            temperature = 2 * kinetic / (0.00831446261815324 * degrees)
            if not np.isfinite(xyz).all() or not all(map(isfinite, (potential, temperature, volume))) or volume <= 0:
                raise ValueError(f"invalid coordinates, potential or box at OpenMM production step {step}")
            nearest = []
            if oxygen and sites:
                to_fractional = np.linalg.inv(box)
                for site in sites:
                    displacement = (xyz[oxygen] - xyz[site]) @ to_fractional
                    delta = (displacement - np.rint(displacement)) @ box
                    nearest.append(float(np.min(np.linalg.norm(delta, axis=1))))
            if next_frame <= until or not rows:
                writer.writeModel(state.getPositions(), periodicBoxVectors=state.getPeriodicBoxVectors())
            else:
                with (destination / "last-frame.dcd").open("wb") as last:
                    terminal = app.DCDFile(last, topology, _TIMESTEP_PS * unit.picoseconds, firstStep=step)
                    terminal.writeModel(state.getPositions(), periodicBoxVectors=state.getPeriodicBoxVectors())
            rows.append({"step": step, "time_ps": state.getTime().value_in_unit(unit.picosecond),
                         "potential_kj_mol": potential, "temperature_kelvin": temperature, "volume_nm3": volume,
                         "nearest_water_oxygen_nm": nearest})
            next_frame += stride
    simulation.saveCheckpoint(str(destination / "checkpoint.cpt"))
    write_json(destination / "sampling.json", {"schema_version": 1, "frames": rows})
    artifacts = ["trajectory.dcd", "checkpoint.cpt", "sampling.json"]
    if (destination / "last-frame.dcd").is_file():
        artifacts.append("last-frame.dcd")
    write_json(destination / "segment.json", {"schema_version": 1, "artifact_sha256": artifact_digests(destination, artifacts)})


def _steps(duration_ns: float) -> int:
    if type(duration_ns) not in (int, float) or not isfinite(duration_ns) or duration_ns <= 0:
        raise ValueError("OpenMM production needs a positive finite duration")
    target = round(duration_ns * (1000 / _TIMESTEP_PS))
    if target < 1 or abs(target * _TIMESTEP_PS - duration_ns * 1000) > 1e-7:
        raise ValueError("OpenMM production duration must span a whole number of 2 fs steps")
    return target


def _segments(target: int):
    segment_steps = round(_SEGMENT_PS / _TIMESTEP_PS)
    stride = round(_FRAME_INTERVAL_PS / _TIMESTEP_PS)
    for number, start in enumerate(range(0, target, segment_steps), start=1):
        stop = min(start + segment_steps, target)
        steps = [*range(start + stride, stop, stride), stop]
        files = ["checkpoint.cpt", "trajectory.dcd", "sampling.json"]
        if stop % stride and len(steps) > 1:
            files.append("last-frame.dcd")
        yield f"segment-{number:04d}", start, stop, steps, files


def _input_evidence(plan: dict, directory: Path, exports: Path | None) -> tuple[dict, int | None, dict | None]:
    exports = exports if exports is not None else locate_exports(directory, plan.get("exports"))
    expected = plan.get("artifact_sha256")
    if not isinstance(expected, dict) or not all(valid_digest(value) for value in expected.values()):
        raise ValueError("OpenMM production plan lacks valid exported-input SHA-256 values")
    models = [name for name in expected if Path(name).suffix == ".xml"]
    coordinates = [name for name in expected if Path(name).suffix in {".cif", ".mmcif"}]
    if len(models) != 1 or len(coordinates) != 1 or "topology-ir.json" not in expected:
        raise ValueError("OpenMM production plan must bind the System XML, coordinate mmCIF, and topology atom map")
    evidence = inspect_artifacts(exports, expected, expected)
    if evidence["status"] != "verified":
        return evidence, None, None
    mapping = read_json(exports / "topology-ir.json")
    topology = app.PDBxFile(str(exports / coordinates[0])).topology
    metals = _metal_sites(mapping)
    if (
        topology.getPeriodicBoxVectors() is None or topology.getNumAtoms() != len(mapping["atoms"])
        or any(type(site) is not int or not 0 <= site < topology.getNumAtoms() for site in metals)
    ):
        raise ValueError("OpenMM exported coordinates or metal sites do not match the periodic topology atom map")
    hamiltonian = None
    planned = plan.get("nonbonded_hamiltonian")
    family = mapping.get("forcefield")
    if family and normalize_forcefield(family) == "charmm36m":
        system = mm.XmlSerializer.deserialize((exports / models[0]).read_text())
        hamiltonian = (
            configure_openmm_charmm(system, topology.getPeriodicBoxVectors())
            if planned is not None else describe_openmm_charmm(system)
        )
    if planned is not None and planned != hamiltonian:
        raise ValueError("OpenMM production nonbonded settings do not reproduce the original plan")
    return evidence, len(metals) if _water_oxygens(topology) else 0, hamiltonian


def _recorded_verification(
    file: Path, target: int, checkpoint: str, plan_hash: str, *, require_plan_hash: bool,
) -> dict:
    record = read_json(file)
    hashes = record.get("artifact_sha256")
    observed = record.get("checkpoint_time_ps")
    if (
        record.get("engine") != "OpenMM" or type(record.get("steps")) is not int or record["steps"] != target
        or record.get("checkpoint_step", target) != target or record.get("checkpoint") != checkpoint
        or type(observed) not in (int, float) or not isfinite(observed)
        or abs(observed - target * _TIMESTEP_PS) > 1e-3
        or not isinstance(hashes, dict) or not valid_digest(hashes.get(checkpoint))
        or not all(valid_digest(value) for value in hashes.values())
    ):
        raise ValueError(f"OpenMM verification does not bind the planned final checkpoint and time: {file}")
    if (require_plan_hash or "plan_sha256" in record) and record.get("plan_sha256") != plan_hash:
        raise ValueError(f"OpenMM production plan changed after checkpoint verification: {file}")
    return record


def _segment_evidence(directory: Path, layout: list, prior_hashes: dict | None) -> dict:
    required = {"equilibrated.cpt"}
    from_segments = {}
    unrecorded, invalid = [], []
    for name, _, _, _, files in layout:
        relative = {f"{name}/{file}" for file in files}
        required.update(relative)
        manifest = f"{name}/segment.json"
        if (directory / manifest).exists():
            required.add(manifest)
            try:
                hashes = read_json(directory / manifest).get("artifact_sha256")
                if not isinstance(hashes, dict) or set(hashes) != set(files) or not all(
                    valid_digest(value) for value in hashes.values()
                ):
                    raise ValueError("missing required segment hashes")
                from_segments.update({f"{name}/{file}": digest for file, digest in hashes.items()})
            except (OSError, ValueError) as exc:
                invalid.append(f"{manifest}: {exc}")
        if prior_hashes is None:
            unrecorded.extend(relative - from_segments.keys())
        elif manifest in prior_hashes:
            required.add(manifest)

    if prior_hashes is None:
        expected = from_segments
    else:
        expected = prior_hashes
        unrecorded.extend(required - expected.keys())
        invalid.extend(
            f"{name}: segment and verification SHA-256 disagree"
            for name, digest in from_segments.items() if name in expected and expected[name] != digest
        )
    evidence = inspect_artifacts(directory, required, expected)
    if unrecorded or invalid:
        evidence["unrecorded_files"] = sorted(set(unrecorded))
        evidence["invalid_records"] = invalid
        if evidence["status"] == "verified":
            evidence["status"] = "incomplete"
        evidence["reason"] = "OpenMM required segment artifacts lack consistent recorded SHA-256 values"
    return evidence


def _sampling_qc(directory: Path, layout: list, metal_count: int, setpoint: float) -> tuple[dict, list[str]]:
    temperatures, nearest = [], []
    first_time = last_time = None
    for name, _, _, steps, _ in layout:
        samples = read_json(directory / name / "sampling.json").get("frames")
        if not isinstance(samples, list) or len(samples) != len(steps):
            raise ValueError(f"OpenMM recorded samples do not cover the planned interval in {name}")
        for row, step in zip(samples, steps, strict=True):
            time, potential, temperature, volume = (
                row[key] for key in ("time_ps", "potential_kj_mol", "temperature_kelvin", "volume_nm3")
            )
            distances = row["nearest_water_oxygen_nm"]
            if (
                type(row["step"]) is not int or row["step"] != step
                or not all(type(value) in (int, float) and isfinite(value)
                           for value in (time, potential, temperature, volume))
                or abs(time - step * _TIMESTEP_PS) > 1e-3
                or temperature <= 0 or volume <= 0
                or not isinstance(distances, list) or len(distances) != metal_count
                or not all(type(value) in (int, float) and isfinite(value) and value >= 0 for value in distances)
            ):
                raise ValueError(f"invalid OpenMM sampling record at step {step} in {name}")
            if first_time is None:
                first_time = time
            last_time = time
            temperatures.append(temperature)
            nearest.append(distances)
    mean = float(np.mean(temperatures))
    distances = np.min(nearest, axis=0).tolist() if metal_count else []
    issues = []
    if abs(mean - setpoint) > 30:
        issues.append("OpenMM mean recorded temperature differs from the setpoint by more than 30 K")
    if distances and min(distances) < 0.10:
        issues.append("OpenMM recorded water oxygen approached a metal within 0.10 nm")
    return {
        "sampling": {"status": "verified", "samples": len(temperatures), "first_time_ps": first_time,
                     "last_time_ps": last_time, "regular_interval_ps": _FRAME_INTERVAL_PS},
        "thermodynamics": {
            "scope": "recorded potential energy, temperature, and periodic volume",
            "temperature_mean_kelvin": mean, "temperature_target_kelvin": setpoint,
            "mean_temperature_tolerance_kelvin": 30, "positive_temperatures_and_volumes": True,
            "finite_potential_energies": True, "status": "verified" if abs(mean - setpoint) <= 30 else "failed",
        },
        "geometry": {
            "scope": "recorded minimum-image distances from each metal to its nearest water oxygen",
            "min_water_oxygen_distance_nm_by_metal": distances, "lower_bound_nm": 0.10,
            "status": ("verified" if min(distances) >= 0.10 else "failed") if distances else "no_applicable_contacts",
        },
    }, issues


def _verify_openmm(
    directory: Path, *, exports: Path | None = None, checkpoint_state: tuple[int, float] | None = None,
) -> tuple[dict, dict]:
    report = trajectory_report(directory, "OpenMM")
    groups = {"plan": {"status": "incomplete"}, "export_inputs": {"status": "incomplete"},
              "production_artifacts": {"status": "incomplete"}, "verification_record": {"status": "incomplete"}}
    details, issues, checked = {}, [], False
    errors = (OSError, RuntimeError, ValueError, TypeError, KeyError, OverflowError, mm.OpenMMException)
    try:
        plan = read_json(directory / "plan.json")
        requested = plan["requested_ns"]
        target = _steps(requested)
        setpoint = plan["temperature_k"]
        if (
            plan.get("engine") != "OpenMM" or type(plan["steps"]) is not int or plan["steps"] != target
            or setpoint != _TEMPERATURE_K or plan.get("pressure_bar") != _PRESSURE_BAR
        ):
            raise ValueError("invalid OpenMM production plan")
        plan_hash = fingerprint({key: value for key, value in plan.items() if key != "exports"})
        groups["plan"]["status"] = "verified"
        report["execution"]["requested_ns"] = requested
        report["engine_details"] = {key: plan.get(key) for key in ("version", "platform")}
        # An absent segment directory cannot establish an arbitrarily long plan.
        segment_steps = round(_SEGMENT_PS / _TIMESTEP_PS)
        segment_count = (target + segment_steps - 1) // segment_steps
        checkpoint = f"segment-{segment_count:04d}/checkpoint.cpt"
        verification = directory / "verification.json"
        prior = None
        if verification.exists():
            try:
                prior = _recorded_verification(
                    verification, target, checkpoint, plan_hash, require_plan_hash="nonbonded_hamiltonian" in plan,
                )
            except errors as exc:
                groups["verification_record"]["reason"] = str(exc)
            else:
                groups["verification_record"]["status"] = "verified"
        elif checkpoint_state is not None:
            groups["verification_record"]["status"] = "verified"
        else:
            groups["verification_record"]["reason"] = "missing OpenMM verification of the final native checkpoint"
        if checkpoint_state is not None:
            state = checkpoint_state
            method = "native checkpoint reload"
        elif prior is not None:
            anchored = inspect_artifacts(directory, [checkpoint], prior["artifact_sha256"])
            state = (target, prior["checkpoint_time_ps"]) if anchored["status"] == "verified" else None
            method = "recorded native checkpoint step/time and matching file SHA-256"
        else:
            state = None
        if state is not None:
            step, time = state
            if step != target or not isfinite(time) or abs(time - target * _TIMESTEP_PS) > 1e-3:
                raise ValueError("OpenMM final checkpoint does not verify the requested step count and time")
            elapsed = target * _TIMESTEP_PS / 1000
            report["execution"].update(status="completed", elapsed_ns=elapsed, checkpoint_step=step, checkpoint_time_ps=time)
            report["checks"]["checkpoint"] = {"status": "verified", "method": method}
            details.update(elapsed_ns=elapsed, steps=target, checkpoint=checkpoint, checkpoint_step=step, checkpoint_time_ps=time)
        try:
            groups["export_inputs"], metal_count, hamiltonian = _input_evidence(plan, directory, exports)
            if hamiltonian is not None:
                details["nonbonded_hamiltonian"] = hamiltonian
                report["engine_details"]["nonbonded_hamiltonian"] = hamiltonian
        except errors as exc:
            groups["export_inputs"]["reason"] = str(exc)
        count_on_disk = sum(path.is_dir() for path in directory.glob("segment-*"))
        if segment_count > count_on_disk:
            groups["production_artifacts"]["reason"] = (
                f"OpenMM plan requires {segment_count} production segment directories, found {count_on_disk}"
            )
        else:
            layout = list(_segments(target))
            native = _segment_evidence(directory, layout, prior["artifact_sha256"] if prior else None)
            groups["production_artifacts"] = native
            if report["execution"]["status"] == "completed" and native["status"] == groups["export_inputs"]["status"] == "verified":
                checks, issues = _sampling_qc(directory, layout, metal_count, setpoint)
                report["checks"].update(checks)
                trajectories = [f"{name}/{file}" for name, _, _, _, files in layout for file in files if file.endswith(".dcd")]
                samples = checks["sampling"]
                if prior and (prior.get("trajectories") != trajectories or prior.get("trajectory_frames") != samples["samples"]):
                    raise ValueError("OpenMM archived trajectory inventory or sample count disagrees with the planned segments")
                report["checks"]["trajectory_files"] = {
                    "status": "verified", "files": len(trajectories),
                    "scope": "recorded segment file SHA-256 values and sampling records",
                }
                report["execution"]["trajectory_frames"] = samples["samples"]
                details.update(
                    trajectory_frames=samples["samples"], trajectories=trajectories,
                    last_time_ps=target * _TIMESTEP_PS, observed_time_ps=samples["last_time_ps"],
                    artifact_sha256=native["sha256"], plan_sha256=plan_hash,
                )
                checked = True
    except errors as exc:
        groups["native_validation"] = {"status": "incomplete", "reason": str(exc)}
    summarize_evidence(report, **groups)
    finish_trajectory_qc(directory, report, checked=checked, issues=issues)
    return report, {"schema_version": 1, **details, **acceptance_fields(report)}


def _production(directory, exports, duration_ns, gpu, threads, seed, names, progress, expected_inputs, process):
    target = _steps(duration_ns)
    if threads < 1 or gpu is not None and gpu < 0 or not 1 <= seed < 2**31 - 1:
        raise ValueError("OpenMM production needs positive threads, a nonnegative GPU index, and a positive 32-bit seed")
    verification, plan_path = directory / "verification.json", directory / "plan.json"
    status_path = directory / "status.json"
    location = export_location(exports, directory)
    fixed = {"schema_version": 1, "engine": "OpenMM", "requested_ns": duration_ns, "steps": target, "seed": seed,
             "temperature_k": _TEMPERATURE_K, "pressure_bar": _PRESSURE_BAR}
    final_segment_number = (target - 1) // round(_SEGMENT_PS / _TIMESTEP_PS) + 1
    final_segment = directory / f"segment-{final_segment_number:04d}"
    archived = final_segment.is_dir() and not (final_segment / "segment.json").is_file()
    has_checkpoint = (directory / "equilibrated.cpt").exists() or any(directory.glob("segment-*/checkpoint.cpt"))
    no_original_plan = not plan_path.is_file() and has_checkpoint
    if verification.exists() or archived or no_original_plan:
        try:
            previous = read_json(plan_path)
        except (OSError, ValueError):
            previous = None
        if previous is not None and previous.get("engine") == "OpenMM" and any(
            key in previous and previous[key] != value for key, value in fixed.items()
        ):
            raise ValueError(f"OpenMM production settings changed. Use a different directory than {directory}")
        qc, report = _verify_openmm(directory, exports=exports)
        if previous is not None and qc["evidence"]["status"] == "verified":
            write_json(plan_path, {**previous, "exports": location})
            write_json(verification, report)
        write_production_status(directory, qc, **process)
        return report
    platform, properties = _platform(gpu, threads)
    hashes = artifact_digests(exports, names)
    if expected_inputs is not None and hashes != {name: expected_inputs.get(name) for name in names}:
        raise ValueError(f"OpenMM files changed since export. Re-run build for {exports}")
    plan = {**fixed, "version": mm.__version__, "platform": platform.getName(),
            "device_properties": properties, "artifact_sha256": hashes, "exports": location}
    system_path, coords_path, mapping_path = names
    mapping = read_json(exports / mapping_path)
    frame = app.PDBxFile(str(exports / coords_path))
    system = mm.XmlSerializer.deserialize((exports / system_path).read_text())
    topology = frame.topology
    if not system.usesPeriodicBoundaryConditions() or topology.getPeriodicBoxVectors() is None:
        raise ValueError("OpenMM production requires a solvated periodic build")
    if len(mapping["atoms"]) != topology.getNumAtoms() or topology.getNumAtoms() != system.getNumParticles():
        raise ValueError("OpenMM coordinates and topology contain different particles")
    charmm = normalize_forcefield(mapping["forcefield"]) == "charmm36m"
    if charmm:
        plan["nonbonded_hamiltonian"] = configure_openmm_charmm(system, topology.getPeriodicBoxVectors())
    if plan_path.is_file():
        previous = read_json(plan_path)
        previous["exports"] = location
        if charmm and "nonbonded_hamiltonian" not in previous:
            if has_checkpoint:
                raise ValueError(
                    "OpenMM CHARMM36m checkpoints used the previous Lennard-Jones protocol. "
                    "Use a new output directory for force-switched production."
                )
            previous["nonbonded_hamiltonian"] = plan["nonbonded_hamiltonian"]
        if previous != plan:
            raise ValueError(
                f"OpenMM production inputs, nonbonded settings, or platform changed. "
                f"Use a different directory than {directory}"
            )
    write_json(plan_path, plan)
    _constraints(system, topology, mapping)
    degrees = 3 * sum(system.getParticleMass(i) > 0 * unit.dalton for i in range(system.getNumParticles()))
    degrees -= system.getNumConstraints() + (3 if any(isinstance(f, mm.CMMotionRemover) for f in system.getForces()) else 0)
    if degrees < 1:
        raise ValueError("OpenMM production requires particles with thermal degrees of freedom")
    barostat = mm.MonteCarloBarostat(_PRESSURE_BAR * unit.bar, _TEMPERATURE_K * unit.kelvin, 0)
    barostat.setRandomNumberSeed(seed + 1)
    system.addForce(barostat)
    integrator = mm.LangevinMiddleIntegrator(_TEMPERATURE_K * unit.kelvin, 1 / unit.picosecond,
                                              _TIMESTEP_PS * unit.picosecond)
    integrator.setRandomNumberSeed(seed)
    sim = app.Simulation(topology, system, integrator, platform, properties)
    initial = directory / "equilibrated.cpt"
    if not initial.is_file():
        write_json(status_path, {**process, "schema_version": 1, "status": "running", "phase": "em"})
        if progress:
            progress("em")
        sim.context.setPositions(frame.positions)
        sim.minimizeEnergy(maxIterations=1000)
        sim.context.setVelocitiesToTemperature(_TEMPERATURE_K * unit.kelvin, seed)
        write_json(status_path, {**process, "schema_version": 1, "status": "running", "phase": "nvt"})
        if progress:
            progress("nvt")
        sim.step(5000)
    barostat.setFrequency(25)
    sim.context.reinitialize(preserveState=not initial.is_file())
    if not initial.is_file():
        write_json(status_path, {**process, "schema_version": 1, "status": "running", "phase": "npt"})
        if progress:
            progress("npt")
        sim.step(50000)
        sim.currentStep = 0
        sim.context.setTime(0 * unit.picosecond)
        with TemporaryDirectory(prefix=".equilibration-", dir=directory) as working:
            checkpoint = Path(working) / initial.name
            sim.saveCheckpoint(str(checkpoint))
            checkpoint.replace(initial)
    previous_segment = initial
    stride = round(_FRAME_INTERVAL_PS / _TIMESTEP_PS)
    metals = _metal_sites(mapping)
    write_json(status_path, {**process, "schema_version": 1, "status": "running", "phase": "prod"})
    if progress:
        progress("prod")
    for name, start, stop, _, files in _segments(target):
        final = directory / name
        if not final.is_dir():
            sim.loadCheckpoint(str(previous_segment))
            if sim.currentStep != start:
                raise ValueError("OpenMM checkpoint step does not match its production interval")
            with TemporaryDirectory(prefix=".production-", dir=directory) as working:
                stage = Path(working) / final.name
                stage.mkdir()
                _samples(sim, topology, stop, stride, degrees, metals, stage)
                stage.replace(final)
        manifest = final / "segment.json"
        try:
            hashes = read_json(manifest).get("artifact_sha256")
            if not isinstance(hashes, dict) or set(hashes) != set(files) or artifact_digests(final, files) != hashes:
                raise ValueError(f"OpenMM segment artifacts changed after checkpointing: {final}")
        except (OSError, ValueError):
            qc, report = _verify_openmm(directory, exports=exports)
            write_production_status(directory, qc, **process)
            return report
        previous_segment = final / "checkpoint.cpt"
    write_json(status_path, {**process, "schema_version": 1, "status": "verifying", "phase": "prod"})
    sim.loadCheckpoint(str(previous_segment))
    checkpoint_time = sim.context.getState().getTime().value_in_unit(unit.picosecond)
    qc, report = _verify_openmm(directory, exports=exports, checkpoint_state=(sim.currentStep, checkpoint_time))
    if qc["evidence"]["status"] == "verified":
        write_json(verification, report)
    write_production_status(directory, qc, **process)
    return report


def run_openmm_production(exports, output, *, duration_ns, gpu, threads, seed,
                          artifacts, progress=None, expected_inputs=None):
    """Run and verify native OpenMM production with atomwise signed export digests."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    files = (artifacts["system"], artifacts["coordinates_mmcif"], "topology-ir.json")
    process = {"pid": os.getpid(), "gpu": gpu, "threads": threads}
    with artifact_lock(output / "run.lock", ValueError(f"OpenMM production is already running in {output}")):
        try:
            return _production(output, exports, duration_ns, gpu, threads, seed, files, progress, expected_inputs, process)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, OverflowError, mm.OpenMMException) as exc:
            write_json(output / "status.json", {**process, "schema_version": 1, "status": "failed", "error": str(exc)})
            raise
