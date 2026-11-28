"""GROMACS equilibration and checkpoint-verified production dynamics."""

from __future__ import annotations

import fcntl
import math
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from .storage import digest_file, read_json, write_json
from .topology import normalize_forcefield


DT_PS = 0.002
NVT_STEPS = 50_000
NPT_STEPS = 100_000

STEP = re.compile(r"^\s*step\s*=\s*(-?\d+)\s*$", re.MULTILINE | re.IGNORECASE)
TIME = re.compile(r"^\s*(?:time|t)\s*=\s*([-+0-9.eE]+)\s*$", re.MULTILINE | re.IGNORECASE)
FRAME = re.compile(r"(Reading|Last)\s+frame\s+(\d+)\s+time\s+([-+0-9.eE]+)", re.IGNORECASE)


def gromacs_executable(override: Path | None = None) -> Path:
    if override is not None:
        path = Path(override).expanduser().absolute()
        if path.is_file() and os.access(path, os.X_OK):
            return path
        raise ValueError(f"GROMACS executable not found at {path}")
    for root in (Path.cwd(), Path(__file__).resolve().parents[2]):
        path = root / ".local/gromacs-2026.4/bin/gmx"
        if path.is_file() and os.access(path, os.X_OK):
            return path
    if path := shutil.which("gmx"):
        return Path(path).absolute()
    raise ValueError("GROMACS executable gmx not found")


def gromacs_version(gmx: Path) -> str:
    version = subprocess.check_output([str(gmx), "--version"], text=True, stderr=subprocess.STDOUT)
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
    cutoff = 1.2 if charmm else 1.0
    common = {
        "cutoff-scheme": "Verlet", "pbc": "xyz", "nstlist": 20,
        "coulombtype": "PME", "rcoulomb": cutoff, "fourierspacing": 0.12,
        "pme-order": 4, "ewald-rtol": "1e-5",
        "vdwtype": "Cut-off", "rvdw": cutoff,
        "vdw-modifier": "Force-switch" if charmm else "Potential-shift",
        "DispCorr": "no" if charmm else "EnerPres",
    }
    if charmm:
        common["rvdw-switch"] = 1.0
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
    volume = abs(float(np.linalg.det(vectors)))
    heights = [volume / np.linalg.norm(np.cross(vectors[i - 1], vectors[i - 2])) for i in range(3)]
    if not np.isfinite(heights).all() or min(heights) <= 2 * cutoff:
        raise ValueError(
            f"minimum periodic box height {min(heights):.4g} nm is too small for {cutoff} nm cutoff. "
            "Use the default solvated build or increase build --padding."
        )


def healthy_log(log: Path) -> None:
    text = log.read_text(errors="replace")
    if re.search(r"LINCS WARNING|fatal error|settle.*could not|constraint failure", text, re.IGNORECASE):
        raise RuntimeError(f"constraint or fatal error recorded in {log}")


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
            healthy_log(log)
            return state
        if state and not 0 <= state[0] <= steps:
            raise ValueError(f"checkpoint step {state[0]} is outside {phase} plan")
    args = ["mdrun", "-deffnm", phase, *launch, "-cpt", "2"]
    if cpt.is_file():
        args.extend(("-cpi", cpt.name, "-append"))
    command(gmx, args, directory, directory / f"{phase}-driver.log", env=env)
    healthy_log(log)
    if not gro.is_file():
        raise RuntimeError(f"phase {phase} has no final coordinates")
    if phase == "em":
        return None
    state = checkpoint(gmx, cpt)
    if state is None or state[0] != steps or abs(state[1] - steps * DT_PS) > 1e-4:
        raise RuntimeError(f"phase {phase} stopped before {steps} steps and {steps * DT_PS} ps. State={state}")
    return state


def production_report(
    gmx: Path, directory: Path, steps: int, stride: int, *,
    dt: float = DT_PS, evidence_dir: Path | None = None,
) -> dict:
    evidence = directory if evidence_dir is None else evidence_dir
    expected_ps = steps * dt
    state = checkpoint(gmx, directory / "prod.cpt")
    if state is None or state[0] != steps or abs(state[1] - expected_ps) > 1e-4:
        raise ValueError(f"production checkpoint does not certify {expected_ps} ps: {state}")
    trajectory, energy = directory / "prod.xtc", directory / "prod.edr"
    if not trajectory.is_file() or not energy.is_file():
        raise ValueError("production trajectory and energy files are both required")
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
        "box_frames": int(box_frames[1]), "trajectory_atoms": int(atom_count[1]) if atom_count else None,
        "first_time_ps": float(first.group(3)), "last_time_ps": float(last.group(3)),
        "trajectory_sha256": digest_file(trajectory), "checkpoint_sha256": digest_file(directory / "prod.cpt"),
        "energy_sha256": digest_file(energy),
        "topology_sha256": digest_file(directory / "prod.tpr") if (directory / "prod.tpr").is_file() else None,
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
    if not all((exports / name).is_file() for name in ("system.top", "system.gro")):
        raise ValueError(f"GROMACS needs system.top and system.gro in {exports}")
    family = "ff19sb" if normalize_forcefield(family) == "amber19sb" else "charmm36m"
    version = gromacs_version(gmx)
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    if gpu is not None:
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    steps = {"nvt": NVT_STEPS, "npt": NPT_STEPS, "prod": prod_steps}
    stages = settings(family, steps, seed)
    check_box(exports / "system.gro", stages["prod"]["rvdw"])
    source = {path.name: digest_file(path) for path in sorted(exports.glob("*.itp"))}
    source.update({name: digest_file(exports / name) for name in ("system.top", "system.gro")})
    plan = {
        "schema_version": 1, "family": family, "exports": str(exports), "inputs_sha256": source,
        "stages": stages, "target_production_ns": prod_steps * DT_PS / 1000,
    }
    launch = runtime(gpu, threads)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"a production run is already active in {directory}") from exc
        plan_path = directory / "plan.json"
        if plan_path.is_file() and read_json(plan_path) != plan:
            raise ValueError(f"production inputs or duration changed. Select a new output directory instead of {directory}")
        write_json(plan_path, plan)
        (directory / "engine-version.txt").write_text(version)
        previous = None
        status_path = directory / "status.json"
        state = {"schema_version": 1, "pid": os.getpid(), "gpu": gpu, "threads": threads}
        try:
            for phase, mdp in stages.items():
                write_json(status_path, {**state, "status": "running", "phase": phase})
                if progress is not None:
                    progress(phase)
                prepare(gmx, directory, exports, phase, mdp, previous)
                phase_launch = runtime(None, threads) if phase == "em" else launch
                run_phase(gmx, directory, phase, mdp["nsteps"], phase_launch, env)
                previous = phase
            write_json(status_path, {**state, "status": "verifying", "phase": "prod"})
            report = production_report(gmx, directory, prod_steps, stages["prod"]["nstxout-compressed"])
            from .trajectory_qc import _run_trajectory_qc

            qc = _run_trajectory_qc(directory, gmx, report)
            report["trajectory_qc"] = {key: qc[key] for key in ("passed", "status", "report")}
            write_json(directory / "verification.json", report)
            write_json(status_path, {**state, "status": "completed", "phase": "prod", "elapsed_ns": report["elapsed_ns"],
                                     "trajectory_qc": report["trajectory_qc"]})
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
            write_json(status_path, {**state, "status": "failed", "phase": phase, "error": str(exc)})
            raise
        return report
