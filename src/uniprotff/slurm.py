"""Persist Slurm submissions and safely attach to existing ORCA jobs."""

from __future__ import annotations

import math
import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .storage import fingerprint, read_json, write_json


class SlurmPending(RuntimeError):
    """A submission is still active or its terminal state is uncertain."""


@dataclass(frozen=True)
class SlurmOptions:
    partition: str | None = None
    account: str | None = None
    walltime: str | None = None
    poll_seconds: float = 5.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.poll_seconds) or self.poll_seconds <= 0:
            raise ValueError("Slurm poll interval must be positive")


def _scheduler(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=False, capture_output=True, text=True, timeout=30)


def _batch_script(path: Path, executable: Path, executable_sha256: str) -> None:
    command = shlex.join([str(executable), "job.inp"])
    prefix = shlex.quote(str(executable.parent))
    executable_path = shlex.quote(str(executable))
    expected_checksum = shlex.quote(executable_sha256 + "  -")
    script = f"""#!/bin/sh
export PATH={prefix}:"$PATH"
if checksum=$(sha256sum < {executable_path}) && [ "$checksum" = {expected_checksum} ]; then
    {command} > job.out 2>&1
    status=$?
else
    printf '%s\\n' "ORCA executable differs from the submitted SHA-256" > job.out
    status=125
fi
printf '%s\\n' "$status" > .slurm-exit.tmp
mv -- .slurm-exit.tmp slurm.exit
exit "$status"
"""
    path.write_text(script, encoding="utf-8")


def _find_submission(name: str) -> str:
    user = os.environ.get("USER")
    command = ["squeue", "--noheader", f"--name={name}", "--format=%A"]
    if user:
        command.append(f"--user={user}")
    result = _scheduler(command)
    if result.returncode == 0:
        job_ids = set(result.stdout.split())
        if len(job_ids) == 1 and next(iter(job_ids)).isdigit():
            return next(iter(job_ids))
    raise SlurmPending(f"submission status for Slurm job {name} is unknown. Check squeue/sacct before resubmitting")


def _submit(
    attempt: Path, executable: Path, executable_sha256: str,
    nprocs: int, memory_mib_per_core: int, options: SlurmOptions,
) -> dict:
    script = attempt / "slurm.sh"
    _batch_script(script, executable, executable_sha256)
    job_name = "uniprotff-" + fingerprint(str(attempt))[:16]
    journal = attempt / "slurm.json"
    data = {"schema_version": 1, "name": job_name, "job_id": None, "cluster": None}
    write_json(journal, data)
    command = [
        "sbatch", "--parsable", f"--chdir={attempt}", "--output=slurm.log",
        f"--job-name={job_name}", "--nodes=1", f"--ntasks={nprocs}", "--cpus-per-task=1",
        f"--mem={math.ceil(nprocs * memory_mib_per_core * 1.30)}M",
    ]
    for flag, value in (("partition", options.partition), ("account", options.account), ("time", options.walltime)):
        if value:
            command.append(f"--{flag}={value}")
    command.append(str(script))
    try:
        result = _scheduler(command)
    except subprocess.TimeoutExpired as exc:
        raise SlurmPending(f"sbatch timed out for {job_name}. Reattach using this job directory") from exc
    if result.returncode:
        raise RuntimeError(f"sbatch failed for {job_name}: {result.stderr.strip()}")
    job_id, _, cluster = result.stdout.strip().partition(";")
    if not job_id.isdigit():
        raise SlurmPending(f"sbatch did not return a numeric job ID for {job_name}")
    data.update(job_id=job_id, cluster=cluster or None)
    write_json(journal, data)
    return data


def _accounting_status(job_id: str, cluster: list[str]) -> tuple[str, str] | None:
    try:
        result = _scheduler([
            "sacct", "--noheader", "--parsable2", f"--jobs={job_id}",
            "--format=JobIDRaw,State,ExitCode", *cluster,
        ])
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if result.returncode:
        return None
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if len(fields) == 3 and fields[0] == job_id:
            return fields[1].split()[0].rstrip("+"), fields[2]
    return None


def _wait(attempt: Path, data: dict, timeout: float | None, options: SlurmOptions) -> str:
    job_id = data["job_id"]
    cluster = [f"--clusters={data['cluster']}"] if data["cluster"] else []
    deadline = None if timeout is None else time.monotonic() + timeout
    no_status = 0
    terminal_failure = {
        "BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "TIMEOUT",
    }
    while True:
        marker = attempt / "slurm.exit"
        if marker.is_file():
            exit_code = int(marker.read_text(encoding="ascii"))
            if exit_code:
                raise RuntimeError(f"ORCA exited with status {exit_code} in Slurm job {job_id}")
            return job_id
        result = _scheduler(["squeue", "--noheader", f"--jobs={job_id}", "--format=%T", *cluster])
        if result.returncode == 0 and result.stdout.strip():
            no_status = 0
        else:
            accounting = _accounting_status(job_id, cluster)
            if accounting and accounting[0] in terminal_failure:
                raise RuntimeError(f"Slurm job {job_id} ended in {accounting[0]} ({accounting[1]})")
            if accounting and accounting == ("COMPLETED", "0:0") and (attempt / "job.out").is_file():
                return job_id
            no_status += 1
            if no_status >= 4:
                raise SlurmPending(f"cannot confirm completion of Slurm job {job_id}. Reattach using this job directory")
        wait = options.poll_seconds
        if deadline is not None:
            wait = min(wait, deadline - time.monotonic())
            if wait <= 0:
                raise SlurmPending(f"Slurm job {job_id} remains attachable. Re-run with --executor slurm")
        time.sleep(wait)


def run_slurm(
    attempt: Path,
    executable: Path,
    *,
    executable_sha256: str,
    nprocs: int,
    memory_mib_per_core: int,
    timeout: float | None,
    options: SlurmOptions,
) -> str:
    record = attempt / "slurm.json"
    try:
        data = read_json(record) if record.is_file() else _submit(
            attempt, executable, executable_sha256, nprocs, memory_mib_per_core, options,
        )
        if data["job_id"] is None:
            data["job_id"] = _find_submission(data["name"])
            write_json(record, data)
        return _wait(attempt, data, timeout, options)
    except subprocess.TimeoutExpired as exc:
        raise SlurmPending(f"scheduler query timed out. Reattach using {attempt}") from exc
