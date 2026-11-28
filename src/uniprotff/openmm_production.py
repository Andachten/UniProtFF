"""Checkpointed OpenMM production for Hamiltonians needing a native XML engine."""

from __future__ import annotations

import fcntl
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import openmm as mm
from openmm import app, unit

from .storage import artifact_digests, read_json, write_json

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


def _samples(simulation, topology, until, stride, degrees, sites, destination):
    rows = []
    start = simulation.currentStep
    next_frame = (start // stride + 1) * stride
    oxygen = [atom.index for atom in topology.atoms()
              if atom.residue.name in {"HOH", "WAT", "SOL"} and atom.element == app.element.oxygen]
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


def _production(directory, exports, duration_ns, gpu, threads, seed, names, progress):
    if not isfinite(duration_ns) or duration_ns <= 0 or threads < 1 or not 1 <= seed < 2**31 - 1:
        raise ValueError("OpenMM production needs positive duration and threads, and a positive 32-bit seed")
    target = round(duration_ns * 1000 / _TIMESTEP_PS)
    if target < 1 or abs(target * _TIMESTEP_PS - duration_ns * 1000) > 1e-7:
        raise ValueError("OpenMM production duration must span a whole number of 2 fs steps")
    platform, properties = _platform(gpu, threads)
    hashes = artifact_digests(exports, names)
    plan = {"schema_version": 1, "engine": "OpenMM", "version": mm.__version__, "platform": platform.getName(),
            "device_properties": properties, "requested_ns": duration_ns, "steps": target, "seed": seed,
            "temperature_k": _TEMPERATURE_K, "pressure_bar": _PRESSURE_BAR, "artifact_sha256": hashes}
    plan_path = directory / "plan.json"
    previous = read_json(plan_path) if plan_path.is_file() else None
    if previous is not None and previous != plan:
        raise ValueError(f"OpenMM production inputs or platform changed. Use a different directory than {directory}")
    write_json(plan_path, plan)
    verification = directory / "verification.json"
    if verification.is_file():
        report = read_json(verification)
        if artifact_digests(directory, report["artifact_sha256"]) == report["artifact_sha256"]:
            return report
    system_path, coords_path, mapping_path = names
    mapping = read_json(exports / mapping_path)
    frame = app.PDBxFile(str(exports / coords_path))
    system = mm.XmlSerializer.deserialize((exports / system_path).read_text())
    topology = frame.topology
    if not system.usesPeriodicBoundaryConditions() or topology.getPeriodicBoxVectors() is None:
        raise ValueError("OpenMM production requires a solvated periodic build")
    if len(mapping["atoms"]) != topology.getNumAtoms() or topology.getNumAtoms() != system.getNumParticles():
        raise ValueError("OpenMM coordinates and topology contain different particles")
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
        if progress:
            progress("em")
        sim.context.setPositions(frame.positions)
        sim.minimizeEnergy(maxIterations=1000)
        sim.context.setVelocitiesToTemperature(_TEMPERATURE_K * unit.kelvin, seed)
        if progress:
            progress("nvt")
        sim.step(5000)
    barostat.setFrequency(25)
    sim.context.reinitialize(preserveState=not initial.is_file())
    if not initial.is_file():
        if progress:
            progress("npt")
        sim.step(50000)
        sim.currentStep = 0
        sim.context.setTime(0 * unit.picosecond)
        with TemporaryDirectory(prefix=".equilibration-", dir=directory) as working:
            checkpoint = Path(working) / initial.name
            sim.saveCheckpoint(str(checkpoint))
            checkpoint.replace(initial)
    paths = [initial.relative_to(directory)]
    previous_segment = initial
    segment_steps, stride = [round(value / _TIMESTEP_PS) for value in (_SEGMENT_PS, _FRAME_INTERVAL_PS)]
    metals = [row["atom_index"] for row in mapping["provenance"].get("metal_sites", [])]
    frames = []
    if progress:
        progress("prod")
    for number, start in enumerate(range(0, target, segment_steps), start=1):
        stop = min(start + segment_steps, target)
        final = directory / f"segment-{number:04d}"
        if not final.is_dir():
            sim.loadCheckpoint(str(previous_segment))
            if sim.currentStep != start:
                raise ValueError("OpenMM checkpoint step does not match its production interval")
            with TemporaryDirectory(prefix=".production-", dir=directory) as working:
                stage = Path(working) / final.name
                stage.mkdir()
                _samples(sim, topology, stop, stride, degrees, metals, stage)
                stage.replace(final)
        previous_segment = final / "checkpoint.cpt"
        manifest = final / "segment.json"
        if manifest.is_file():
            hashes = read_json(manifest)["artifact_sha256"]
            if artifact_digests(final, hashes) != hashes:
                raise ValueError(f"OpenMM segment artifacts changed after checkpointing: {final}")
            paths.append(manifest.relative_to(directory))
        paths.extend(path.relative_to(directory) for path in (previous_segment, final / "trajectory.dcd", final / "sampling.json"))
        if (final / "last-frame.dcd").is_file():
            paths.append((final / "last-frame.dcd").relative_to(directory))
        frames.extend(read_json(final / "sampling.json")["frames"])
    time_ps = frames[-1]["time_ps"]
    expected = [*range(stride, target, stride), target]
    if [row["step"] for row in frames] != expected or abs(time_ps - duration_ns * 1000) > 1e-3:
        raise ValueError("OpenMM production sampling does not verify the requested duration")
    temperature = np.asarray([row["temperature_kelvin"] for row in frames])
    nearest = np.asarray([row["nearest_water_oxygen_nm"] for row in frames])
    checks = {
        "temperature_mean_kelvin": float(temperature.mean()),
        "temperature_target_kelvin": _TEMPERATURE_K,
        "finite_energies_positions_and_positive_boxes": True,
        "min_water_oxygen_distance_nm_by_metal": nearest.min(axis=0).tolist() if nearest.size else [],
    }
    passed = abs(checks["temperature_mean_kelvin"] - _TEMPERATURE_K) <= 30 and (
        not nearest.size or float(nearest.min()) >= 0.10
    )
    qc = {"schema_version": 1, "engine": "OpenMM", "status": "passed" if passed else "failed",
          "passed": passed, "report": str(directory / "trajectory-qc.json"), "checks": checks}
    write_json(directory / "trajectory-qc.json", qc)
    sim.loadCheckpoint(str(previous_segment))
    if sim.currentStep != target:
        raise ValueError("OpenMM final checkpoint does not verify the requested duration")
    exact_time = target * _TIMESTEP_PS
    checkpoint_time = sim.context.getState().getTime().value_in_unit(unit.picosecond)
    if abs(checkpoint_time - exact_time) > 1e-3:
        raise ValueError("OpenMM checkpoint time differs from its verified step count")
    report = {
        "schema_version": 1, "engine": "OpenMM", "passed": passed, "elapsed_ns": exact_time / 1000,
        "steps": target, "trajectory_frames": len(frames),
        "trajectories": [str(path) for path in paths if path.suffix == ".dcd"],
        "checkpoint": str(previous_segment.relative_to(directory)),  "checkpoint_time_ps": exact_time,
        "last_time_ps": exact_time, "observed_time_ps": time_ps, "trajectory_qc": qc,
        "artifact_sha256": artifact_digests(directory, [*paths, "trajectory-qc.json"]),
    }
    write_json(verification, report)
    return report


def run_openmm_production(exports, output, *, duration_ns, gpu, threads, seed, artifacts, progress=None):
    """Run and verify native OpenMM production with atomwise signed export digests."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    files = (artifacts["system"], artifacts["coordinates_mmcif"], "topology-ir.json")
    with (output / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"OpenMM production is already running in {output}") from exc
        return _production(output, exports, duration_ns, gpu, threads, seed, files, progress)
