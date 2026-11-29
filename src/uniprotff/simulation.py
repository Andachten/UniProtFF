"""GROMACS equilibration and checkpoint-verified production dynamics."""

from __future__ import annotations

import math
import os
import re
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from .external_tools import tool_path, validate_tool
from .production_evidence import acceptance_fields, export_location, write_production_status
from .production_hamiltonian import CHARMM_CUTOFF_NM, CHARMM_LJ_SWITCH_NM, check_periodic_cutoff
from .storage import artifact_digests, artifact_lock, read_json, write_json
from .topology import normalize_forcefield


DT_PS = 0.002
NVT_STEPS = 50_000
NPT_STEPS = 100_000

STEP = re.compile(r"^\s*step\s*=\s*(-?\d+)\s*$", re.MULTILINE | re.IGNORECASE)
TIME = re.compile(r"^\s*(?:time|t)\s*=\s*([-+0-9.eE]+)\s*$", re.MULTILINE | re.IGNORECASE)
FRAME = re.compile(r"(Reading|Last)\s+frame\s+(\d+)\s+time\s+([-+0-9.eE]+)", re.IGNORECASE)


def gromacs_executable(override: Path | None = None, *, gpu: bool = False) -> Path:
    path = tool_path("gromacs", override, gpu=gpu)
    validate_tool("gromacs", path)
    return path


def gromacs_version(gmx: Path) -> str:
    version = subprocess.check_output([str(gmx), "--version"], text=True, stderr=subprocess.STDOUT, timeout=15)
    if not re.search(r"GROMACS version:\s+2026\.4(?:\s|$)", version):
        raise ValueError(f"expected GROMACS 2026.4 at {gmx}")
    return version


def command(
    gmx: Path, arguments: list[str], cwd: Path, log: Path, input_text: str | None = None,
    *, env: Mapping[str, str] | None = None,
) -> None:
    with log.open("a") as output:
        output.write("\n" + " ".join([str(gmx), *map(str, arguments)]) + "\n")
        output.flush()
        result = subprocess.run(
            [str(gmx), *map(str, arguments)], cwd=cwd, text=True,
            input=input_text, stdout=output, stderr=subprocess.STDOUT, env=env,
        )
    if result.returncode:
        raise RuntimeError(f"GROMACS returned {result.returncode}. See {log}")


def checkpoint(gmx: Path, file: Path) -> tuple[int, float] | None:
    if not file.is_file():
        return None
    result = subprocess.run([str(gmx), "dump", "-cp", str(file)], cwd=file.parent, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    step, time = STEP.search(result.stdout), TIME.search(result.stdout)
    if not step or not time or not math.isfinite(float(time.group(1))):
        raise ValueError(f"missing step or time in checkpoint {file}")
    return int(step.group(1)), float(time.group(1))


def settings(family: str, steps: dict[str, int], seed: int) -> dict[str, dict]:
    charmm = family == "charmm36m"
    cutoff = CHARMM_CUTOFF_NM if charmm else 1.0
    common = {
        "cutoff-scheme": "Verlet", "pbc": "xyz", "nstlist": 20,
        "coulombtype": "PME", "rcoulomb": cutoff, "fourierspacing": 0.12,
        "pme-order": 4, "ewald-rtol": "1e-5",
        "vdwtype": "Cut-off", "rvdw": cutoff,
        "vdw-modifier": "Force-switch" if charmm else "Potential-shift",
        "DispCorr": "no" if charmm else "EnerPres",
    }
    if charmm:
        common["rvdw-switch"] = CHARMM_LJ_SWITCH_NM
    em = {
        **common, "integrator": "steep", "nsteps": 5_000, "emtol": 500, "emstep": 0.001,
        "constraints": "none", "nstlog": 100, "nstenergy": 100,
    }
    dynamics = {
        **common, "integrator": "md", "dt": DT_PS, "tinit": 0, "init-step": 0,
        "constraints": "h-bonds", "constraint-algorithm": "lincs",
        "lincs-iter": 1, "lincs-order": 6, "continuation": "yes",
        "tcoupl": "V-rescale", "tc-grps": "System", "tau-t": 1.0, "ref-t": 300,
        "pcoupl": "C-rescale", "pcoupltype": "isotropic", "tau-p": 5.0,
        "ref-p": 1.0, "compressibility": "4.5e-5", "gen-vel": "no", "ld-seed": seed,
        "nstxout": 0, "nstvout": 0, "nstfout": 0, "nstlog": 10_000,
        "nstcalcenergy": 100, "nstenergy": 5_000, "nstxout-compressed": 0, "nstcomm": 100,
    }
    nvt = {
        **dynamics, "nsteps": steps["nvt"], "pcoupl": "no", "continuation": "no",
        "gen-vel": "yes", "gen-temp": 300, "gen-seed": seed, "nstlog": 1_000, "nstenergy": 1_000,
    }
    npt = {**dynamics, "nsteps": steps["npt"], "nstlog": 1_000, "nstenergy": 1_000}
    prod = {**dynamics, "nsteps": steps["prod"], "nstxout-compressed": min(5_000, steps["prod"])}
    return {"em": em, "nvt": nvt, "npt": npt, "prod": prod}


def check_box(gro: Path, cutoff: float) -> None:
    sizes = list(map(float, gro.read_text().splitlines()[-1].split()))
    if len(sizes) == 3:
        vectors = np.diag(sizes)
    elif len(sizes) == 9:
        vectors = np.asarray([[sizes[0], sizes[3], sizes[4]],
                              [sizes[5], sizes[1], sizes[6]],
                              [sizes[7], sizes[8], sizes[2]]])
    else:
        raise ValueError(f"invalid GROMACS periodic box in {gro}")
    check_periodic_cutoff(vectors, cutoff)


def healthy_log(log: Path, *, finished: bool = False) -> None:
    text = log.read_text(errors="replace")
    if re.search(r"LINCS WARNING|fatal error|settle.*could not|constraint failure", text, re.IGNORECASE):
        raise RuntimeError(f"constraint or fatal error recorded in {log}")
    if finished and "Finished mdrun" not in text:
        raise ValueError(f"production dynamics log lacks a finished mdrun record: {log}")


def runtime(gpu: int | None, threads: int) -> list[str]:
    base = ["-ntmpi", "1", "-ntomp", str(threads), "-pin", "off"]
    if gpu is None:
        return base + ["-nb", "cpu", "-pme", "cpu"]
    return base + ["-nb", "gpu", "-pme", "gpu", "-bonded", "auto", "-update", "auto", "-gpu_id", "0"]


def prepare(gmx: Path, directory: Path, exports: Path, phase: str, mdp: dict,
            previous: str | None) -> None:
    tpr = directory / f"{phase}.tpr"
    if tpr.is_file():
        return
    coordinates = exports / "system.gro" if previous is None else directory / f"{previous}.gro"
    mdp_path = directory / f"{phase}.mdp"
    mdp_path.write_text("".join(f"{key:<26} = {value}\n" for key, value in mdp.items()))
    partial = directory / f"{phase}.partial.tpr"
    arguments = [
        "grompp", "-f", mdp_path, "-c", coordinates, "-p", exports / "system.top",
        "-o", partial, "-po", directory / f"{phase}-effective.mdp",
    ]
    if previous and phase in ("npt", "prod"):
        arguments.extend(("-t", directory / f"{previous}.cpt"))
    command(gmx, arguments, exports, directory / f"{phase}-grompp.log")
    partial.replace(tpr)


def run_phase(
    gmx: Path, directory: Path, phase: str, steps: int, launch: list[str], env: Mapping[str, str],
) -> tuple[int, float] | None:
    log, cpt, gro = (directory / f"{phase}.{extension}" for extension in ("log", "cpt", "gro"))
    if phase == "em":
        if gro.is_file() and log.is_file() and "Finished mdrun" in log.read_text(errors="replace"):
            healthy_log(log)
            return None
    else:
        state = checkpoint(gmx, cpt)
        if state and state[0] == steps and gro.is_file():
            if abs(state[1] - steps * DT_PS) > 1e-4:
                raise ValueError(f"checkpoint time {state[1]} ps is inconsistent with the {phase} plan")
            if phase != "prod":
                healthy_log(log)
            return state
        if state and not 0 <= state[0] <= steps:
            raise ValueError(f"checkpoint step {state[0]} is outside {phase} plan")
    args = ["mdrun", "-deffnm", phase, *launch, "-cpt", "2"]
    if cpt.is_file():
        args.extend(("-cpi", cpt.name, "-append"))
    command(gmx, args, directory, directory / f"{phase}-driver.log", env=env)
    if phase != "prod":
        healthy_log(log)
    if not gro.is_file():
        raise RuntimeError(f"phase {phase} has no final coordinates")
    if phase == "em":
        return None
    state = checkpoint(gmx, cpt)
    if state is None or state[0] != steps or abs(state[1] - steps * DT_PS) > 1e-4:
        raise RuntimeError(f"phase {phase} stopped before {steps} steps and {steps * DT_PS} ps. State={state}")
    return state


def read_tpr_parameters(gmx: Path, tpr: Path, mdp: Path, log: Path) -> dict:
    with log.open("w") as output:
        subprocess.run(
            [str(gmx), "dump", "-s", str(tpr), "-om", str(mdp)],
            cwd=tpr.parent, stdout=subprocess.DEVNULL, stderr=output, check=True,
        )
    return {key.strip().lower(): value.partition(";")[0].strip()
            for line in mdp.read_text().splitlines()
            if "=" in line and not line.lstrip().startswith(";")
            for key, _, value in [line.partition("=")]}


def verify_production_tpr(gmx: Path, directory: Path, evidence: Path, settings: dict) -> dict:
    fields = read_tpr_parameters(gmx, directory / "prod.tpr", evidence / "prod-tpr.mdp", evidence / "prod-tpr-check.log")
    timing = ("nsteps", "nstenergy", "nstxout-compressed", "dt", "tinit", "init-step")
    numeric = ("rcoulomb", "rvdw", "rvdw-switch", "ewald-rtol", "fourierspacing", "pme-order")
    for name in (*timing, *(name for name in numeric if name in settings)):
        default = DT_PS if name == "dt" else 0
        if name not in fields or not math.isclose(float(fields[name]), float(settings.get(name, default)),
                                                   rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"production TPR {name} disagrees with plan.json")
    for native, planned in (("coulombtype", "coulombtype"), ("vdw-type", "vdwtype"),
                            ("vdw-modifier", "vdw-modifier"), ("dispcorr", "DispCorr")):
        if planned in settings and fields.get(native, "").casefold() != str(settings[planned]).casefold():
            raise ValueError(f"production TPR {native} disagrees with plan.json")
    return gromacs_nonbonded_settings(fields)


def gromacs_nonbonded_settings(fields: dict) -> dict:
    return {
        "source": "native GROMACS TPR",
        "electrostatics": {
            "method": fields["coulombtype"], "modifier": fields["coulomb-modifier"],
            "cutoff_nm": float(fields["rcoulomb"]), "ewald_rtol": float(fields["ewald-rtol"]),
            "pme_order": int(fields["pme-order"]), "fourier_spacing_nm": float(fields["fourierspacing"]),
            "pme_grid": [int(fields[f"fourier-n{axis}"]) for axis in "xyz"],
        },
        "van_der_waals": {
            "method": fields["vdw-type"], "modifier": fields["vdw-modifier"],
            "cutoff_nm": float(fields["rvdw"]), "switch_nm": float(fields["rvdw-switch"]) or None,
            "dispersion_correction": fields["dispcorr"].casefold() != "no",
            "dispersion_correction_mode": fields["dispcorr"],
        },
    }


def production_report(
    gmx: Path, directory: Path, steps: int, stride: int, *,
    dt: float = DT_PS, evidence_dir: Path | None = None,
    checkpoint_state: tuple[int, float] | None = None, source_sha256: dict | None = None,
) -> dict:
    evidence = directory if evidence_dir is None else evidence_dir
    expected_ps = steps * dt
    state = checkpoint_state if checkpoint_state is not None else checkpoint(gmx, directory / "prod.cpt")
    if state is None or state[0] != steps or abs(state[1] - expected_ps) > 1e-4:
        raise ValueError(f"production checkpoint does not certify {expected_ps} ps: {state}")
    trajectory, energy = directory / "prod.xtc", directory / "prod.edr"
    if source_sha256 is None:
        source_sha256 = artifact_digests(directory, ("prod.xtc", "prod.edr", "prod.cpt", "prod.tpr"))
    result = subprocess.run([str(gmx), "check", "-f", str(trajectory)], cwd=directory, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    (evidence / "prod-trajectory-check.log").write_text(result.stdout)
    matches = list(FRAME.finditer(result.stdout))
    first = next((match for match in matches if match.group(1).lower() == "reading"), None)
    last = next((match for match in reversed(matches) if match.group(1).lower() == "last"), None)
    last_frame = steps // stride
    last_frame_ps = last_frame * stride * dt
    box_frames = re.search(r"^\s*Box\s+(\d+)", result.stdout, re.MULTILINE)
    atom_count = re.search(r"^\s*#\s*Atoms\s+(\d+)", result.stdout, re.MULTILINE)
    if (
        first is None or last is None or int(first.group(2)) != 0 or abs(float(first.group(3))) > 1e-3
        or int(last.group(2)) != last_frame or abs(float(last.group(3)) - last_frame_ps) > 1e-3
    ):
        raise ValueError("trajectory does not match the production sampling schedule")
    if box_frames is None or int(box_frames[1]) != last_frame + 1:
        raise ValueError("trajectory lacks periodic box vectors in one or more frames")
    coordinates = re.search(r"^\s*Coords\s+(\d+)", result.stdout, re.MULTILINE)
    if coordinates is None or int(coordinates[1]) != last_frame + 1 or atom_count is None or int(atom_count[1]) < 1:
        raise ValueError("trajectory lacks coordinates or a valid atom count")
    thermo = evidence / "thermo.xvg"
    selections = ["Potential", "Temperature", "Pressure", "Density"]
    command(gmx, ["energy", "-f", energy, "-o", thermo], evidence, evidence / "prod-energy.log",
            "\n".join([*selections, "0", ""]))
    with thermo.open() as stream:
        values = np.loadtxt((line for line in stream if not line.startswith(("@", "#"))), ndmin=2)
    if values.shape[1] != 5 or not np.isfinite(values).all():
        raise ValueError("production thermodynamic series is incomplete or nonfinite")
    return {
        "schema_version": 1, "steps": steps, "dt_ps": dt, "elapsed_ps": state[1],
        "elapsed_ns": state[1] / 1000,
        "checkpoint_step": state[0], "checkpoint_time_ps": state[1],
        "trajectory_frames": int(last.group(2)) + 1,
        "trajectory_stride_steps": stride,
        "box_frames": int(box_frames[1]), "trajectory_atoms": int(atom_count[1]),
        "first_time_ps": float(first.group(3)), "last_time_ps": float(last.group(3)),
        "trajectory_sha256": source_sha256["prod.xtc"], "checkpoint_sha256": source_sha256["prod.cpt"],
        "energy_sha256": source_sha256["prod.edr"], "topology_sha256": source_sha256["prod.tpr"],
        "thermodynamic_samples": len(values),
        "thermo_mean": dict(zip(selections, values[:, 1:].mean(axis=0).tolist(), strict=True)),
    }


def run_production(
    exports: Path,
    output_dir: Path,
    gmx: Path,
    *,
    family: str,
    duration_ns: float = 10.0,
    gpu: int | None = None,
    threads: int = 2,
    seed: int = 2026,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Run EM, 100 ps NVT, 200 ps NPT, then a separately timed production segment."""
    exports, directory, gmx = (path.resolve() for path in (exports, output_dir, gmx))
    if not math.isfinite(duration_ns) or duration_ns <= 0:
        raise ValueError("--ns must be a positive finite duration")
    step_count = duration_ns * (1000 / DT_PS)
    if not math.isfinite(step_count) or step_count >= 2**63:
        raise ValueError("--ns exceeds the GROMACS step count range")
    prod_steps = round(step_count)
    if prod_steps < 1 or not math.isclose(prod_steps * DT_PS / 1000, duration_ns, rel_tol=0, abs_tol=1e-12):
        raise ValueError("--ns must span a whole number of 2 fs integration steps")
    if threads < 1 or gpu is not None and gpu < 0:
        raise ValueError("threads must be positive and the GPU index must be nonnegative")
    if seed < 0 or seed > 2**31 - 1:
        raise ValueError("seed must be a nonnegative 32-bit integer")
    from .trajectory_qc import _input_integrity, _run_trajectory_qc

    family = "ff19sb" if normalize_forcefield(family) == "amber19sb" else "charmm36m"
    version = gromacs_version(gmx)
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    if gpu is not None:
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    stages = settings(family, {"nvt": NVT_STEPS, "npt": NPT_STEPS, "prod": prod_steps}, seed)
    target = prod_steps * DT_PS / 1000
    launch = runtime(gpu, threads)
    directory.mkdir(parents=True, exist_ok=True)
    with artifact_lock(directory / "run.lock", RuntimeError(f"a production run is already active in {directory}")):
        plan_path, verification = directory / "plan.json", directory / "verification.json"
        location = export_location(exports, directory)
        plan = {"schema_version": 1, "family": family, "stages": stages, "target_production_ns": target}
        resumable = False
        if plan_path.is_file():
            try:
                previous_plan = read_json(plan_path)
            except (OSError, ValueError):
                pass
            else:
                if any(previous_plan.get(key) != value for key, value in plan.items()):
                    raise ValueError(f"production inputs or duration changed. Select a new output directory instead of {directory}")
                plan = previous_plan
                resumable = True
        elif not verification.exists() and not any((directory / f"{stage}.tpr").exists() for stage in stages) and not (
            directory / "prod.cpt"
        ).exists():
            names = {"system.top", "system.gro", "system.itp", *(path.name for path in exports.glob("*.itp"))}
            plan["inputs_sha256"] = artifact_digests(exports, names)
            plan["exports"] = location
            write_json(plan_path, plan)
            resumable = True
        status_path = directory / "status.json"
        process = {"schema_version": 1, "pid": os.getpid(), "gpu": gpu, "threads": threads}
        phase = "prod"
        try:
            # A completed checkpoint sends us straight to acceptance. Regenerating
            # missing production files here would replace the original evidence.
            may_integrate = resumable and not verification.exists()
            state = checkpoint(gmx, directory / "prod.cpt") if may_integrate else None
            final_checkpoint = state is not None and state[0] == prod_steps
            if may_integrate and not final_checkpoint:
                inputs, _ = _input_integrity(plan, directory, exports)
                if inputs["status"] == "verified":
                    plan["exports"] = location
                    plan["topology_ir_sha256"] = inputs["sha256"]["topology-ir.json"]
                    write_json(plan_path, plan)
                    check_box(exports / "system.gro", stages["prod"]["rvdw"])
                    (directory / "engine-version.txt").write_text(version)
                    previous = None
                    for phase, mdp in stages.items():
                        write_json(status_path, {**process, "status": "running", "phase": phase})
                        if progress is not None:
                            progress(phase)
                        prepare(gmx, directory, exports, phase, mdp, previous)
                        phase_launch = runtime(None, threads) if phase == "em" else launch
                        run_phase(gmx, directory, phase, mdp["nsteps"], phase_launch, env)
                        previous = phase
            write_json(status_path, {**process, "status": "verifying", "phase": "prod"})
            qc, duration, recorded = _run_trajectory_qc(directory, gmx, exports=exports, during_simulate=True)
            report = {"schema_version": 1, **duration, **acceptance_fields(qc)}
            if recorded is not None:
                report["recorded_production_sha256"] = recorded
                if verification.is_file() or qc["execution"]["status"] == "completed":
                    write_json(verification, report)
            if qc["evidence"].get("export_inputs", {}).get("status") == "verified":
                plan["exports"] = location
                plan["topology_ir_sha256"] = qc["evidence"]["export_inputs"]["sha256"]["topology-ir.json"]
                write_json(plan_path, plan)
            write_production_status(directory, qc, **process)
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
            write_json(status_path, {**process, "status": "failed", "phase": phase, "error": str(exc)})
            raise
        return report
