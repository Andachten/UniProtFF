"""Prepare and run isolated ORCA calculations with durable atom mappings."""

from __future__ import annotations

import fcntl
import os
import re
import signal
import subprocess
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path

from tempfile import TemporaryDirectory

import gemmi
import numpy as np
from opi.input.core import Input
from opi.input.structures.structure import Structure
from opi.output.core import Output, PropertyResults
from pydantic import ValidationError
from scipy.spatial.distance import pdist

from .fitting.bonded import read_orca_hessian, read_orca_normal_mode
from .qm_artifacts import (
    CmapPoint, CmapScan, DihedralScan, build_esp_grid, read_cmap_scan, read_dihedral_scan, read_esp, write_vpot_grid,
)
from .slurm import SlurmOptions, SlurmPending, run_slurm
from .storage import digest_file as _digest
from .storage import artifact_digests, fingerprint
from .storage import read_json as _read_json
from .storage import write_json as _write_json
from .structures import Atom, atomic_numbers


_TASK_KEYWORDS = {
    "energy": (),
    "opt": ("Opt",),
    "freq": ("Freq",),
    "opt-freq": ("Opt", "Freq"),
    "esp": ("KeepDens",),
    "scan": ("Opt",),
    "cmap-scan": ("Opt",),
    "cmap-point": ("Opt",),
}
_RELATIVISTIC_MODES = ("auto", "none", "ecp", "x2c", "dkh", "zora")
_RELATIVISTIC_KEYWORDS = {"x2c": "X2C", "dkh": "DKH2", "zora": "ZORA"}
_KEYWORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+*().,-]*")


_PROJECT_ORCA = Path(__file__).resolve().parents[2] / ".local" / "orca-6.1.1" / "orca"
_RECOVERY_DISPLACEMENT_ANGSTROM = 0.30
_SOFT_IMAGINARY_CM1 = -20.0
_SCF_RECOVERY_STEPS = (("SlowConv", 300), ("TRAH", 500))
_SCF_FAILURE = re.compile(r"(?:SCF\s+NOT CONVERGED AFTER|SCF has not converged|SCF failed to converge)", re.I)
_SCF_SUCCESS = re.compile(r"SCF (?:IS )?CONVERGED AFTER", re.I)
_SCF_BLOCK = re.compile(r"^%scf\n  MaxIter [0-9]+\nend\n", re.M)


class ScfNotConverged(RuntimeError):
    """ORCA reported an electronic SCF convergence failure."""


class MinimumNotFound(RuntimeError):
    """A converged calculation did not certify a local minimum for fitting."""


@dataclass(frozen=True)
class OrcaSettings:
    charge: int
    multiplicity: int
    method: str = "B3LYP"
    basis: str | None = "def2-SVP"
    task: str = "opt-freq"
    nprocs: int = 1
    memory_mib_per_core: int = 512
    scan: DihedralScan | CmapScan | CmapPoint | None = None
    relativistic: str = "auto"
    element_basis: dict[str, str] | None = None
    tight_optimization: bool = False
    scf_max_iterations: int | None = None

    def relativity(self, numbers: list[int]) -> dict:
        """Resolve the basis-dependent scalar relativistic Hamiltonian."""
        mode = self.relativistic.casefold()
        if mode not in _RELATIVISTIC_MODES:
            raise ValueError(f"unknown ORCA relativity mode {self.relativistic!r}")
        basis = (self.basis or "").casefold()
        element_basis = {}
        for symbol, basis_name in (self.element_basis or {}).items():
            element = gemmi.Element(symbol)
            if element.atomic_number not in numbers or not _KEYWORD.fullmatch(basis_name):
                raise ValueError(f"invalid ORCA basis override {symbol}={basis_name} for this geometry")
            if element.name in element_basis:
                raise ValueError(f"duplicate basis override for {element.name}")
            element_basis[element.name] = basis_name
        heavy = sorted({number for number in numbers if number >= 37})
        basis_mode = next((name for name in _RELATIVISTIC_KEYWORDS if basis.startswith(name + "-")), None)
        def2_ecp = bool(heavy and basis.startswith("def2-") and max(heavy) <= 86)
        if mode == "auto":
            if heavy and not (basis_mode or def2_ecp):
                raise ValueError("heavy-element QM requires a supported scalar-relativistic basis or def2-ECP")
            mode = basis_mode or ("ecp" if def2_ecp else "none")
        if mode == "ecp" and not def2_ecp:
            raise ValueError("the configured ECP pathway requires def2 for elements Rb through Rn")
        if mode in _RELATIVISTIC_KEYWORDS and basis_mode != mode:
            raise ValueError(f"{mode.upper()} requires a corresponding recontracted basis")
        override_modes = {
            symbol: name.casefold().removeprefix("sarc-").removeprefix("sarc2-").removeprefix("ma-")
            for symbol, name in element_basis.items()
        }
        if mode in _RELATIVISTIC_KEYWORDS and any(
            not name.startswith(mode + "-") for name in override_modes.values()
        ):
            raise ValueError("per-element all-electron bases must match the requested relativistic Hamiltonian")
        for number in heavy:
            symbol = gemmi.Element(number).name
            if mode in {"dkh", "zora"} and not element_basis.get(symbol, "").casefold().startswith(("sarc-", "sarc2-")):
                raise ValueError(f"{symbol} requires a compatible SARC basis override for {mode.upper()}")
            if mode == "x2c" and number > 86:
                raise ValueError(f"{symbol} is beyond ORCA's built-in X2C bases through Rn; use DKH or ZORA with SARC")
        if mode == "ecp" and any(
            not name.casefold().startswith("def2-") for symbol, name in element_basis.items()
            if gemmi.Element(symbol).atomic_number >= 37
        ):
            raise ValueError("def2-ECP must use an associated def2 orbital basis on the heavy element")
        if mode == "none" and (basis_mode or def2_ecp):
            raise ValueError("the specified basis implies a relativistic calculation")
        return {
            "mode": mode, "basis": self.basis, "element_basis": element_basis, "heavy_atomic_numbers": heavy,
            "keyword": _RELATIVISTIC_KEYWORDS.get(mode), "effective_core_potential": "def2-ECP" if mode == "ecp" else None,
        }

    def validate(self, numbers: list[int]) -> None:
        if self.task not in _TASK_KEYWORDS:
            raise ValueError(f"unsupported ORCA task: {self.task!r}")
        if self.nprocs < 1 or self.memory_mib_per_core < 1:
            raise ValueError("nprocs and memory per core must be positive")
        if self.scf_max_iterations is not None and (
            type(self.scf_max_iterations) is not int or self.scf_max_iterations < 1
        ):
            raise ValueError("SCF iteration limit must be a positive integer")
        for keyword in [self.method, *([self.basis] if self.basis else [])]:
            if not _KEYWORD.fullmatch(keyword):
                raise ValueError(f"invalid ORCA method or basis keyword: {keyword!r}")
        electrons = sum(numbers) - self.charge
        unpaired = self.multiplicity - 1
        if electrons < 1 or not 0 <= unpaired <= electrons or (electrons - unpaired) % 2:
            raise ValueError(f"charge {self.charge} and multiplicity {self.multiplicity} are incompatible with {electrons} electrons")
        if self.task in ("opt", "opt-freq", "freq", "scan", "cmap-scan", "cmap-point") and len(numbers) < 2:
            raise ValueError("optimization and vibrational tasks need two or more atoms")
        scan_type = {
            "scan": DihedralScan, "cmap-scan": CmapScan, "cmap-point": CmapPoint,
        }.get(self.task, type(None))
        if not isinstance(self.scan, scan_type):
            raise ValueError("supply matching scan indices and angles for the configured constrained optimization")
        if self.scan is not None:
            self.scan.validate(len(numbers))


def load_xyz(path: Path) -> list[Atom]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError("an XYZ file needs an atom count and a comment line")
    atom_count = int(lines[0].strip())
    if atom_count < 1 or len(lines) < atom_count + 2 or any(line.strip() for line in lines[atom_count + 2:]):
        raise ValueError("provide one complete geometry in the XYZ file")
    geometry = Structure.from_xyz(path)
    return [
        Atom(atom.element.value, tuple(atom.get_coords_as_list()), {"xyz_atom_index": index})
        for index, atom in enumerate(geometry.atoms, start=1)
    ]


def _scf_block(max_iterations: int) -> str:
    return f"%scf\n  MaxIter {max_iterations}\nend\n"


def _scf_recovery_input(contents: str, recovery: dict) -> str:
    contents = _SCF_BLOCK.sub("", contents)
    keyword_line = re.search(r"^! [^\n]+\n", contents, re.M)
    if keyword_line is None:
        raise ValueError("the prepared ORCA input has no method keyword line")
    recovered_keywords = keyword_line.group().rstrip() + f" {recovery['keyword']}\n"
    return (
        contents[:keyword_line.start()]
        + recovered_keywords
        + _scf_block(recovery["max_iterations"])
        + contents[keyword_line.end():]
    )


def _failed_scf(log: Path) -> bool:
    if not log.is_file():
        return False
    failed = False
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if _SCF_FAILURE.search(line):
                failed = True
            elif _SCF_SUCCESS.search(line):
                failed = False
    return failed


def _format_input(geometry: Structure, settings: OrcaSettings, relativity: dict) -> str:
    orca_input = Input()
    orca_input.ncores = settings.nprocs
    orca_input.memory = settings.memory_mib_per_core
    keywords = [settings.method]
    if settings.basis:
        keywords.append(settings.basis)
    if relativity["keyword"]:
        keywords.append(relativity["keyword"])
    keywords.append("TightSCF")
    if settings.tight_optimization and settings.task in ("opt", "opt-freq"):
        keywords.append("TightOpt")
    keywords.extend(_TASK_KEYWORDS[settings.task])
    orca_input.add_arbitrary_string("! " + " ".join(keywords))
    if settings.scf_max_iterations is not None:
        orca_input.add_arbitrary_string(_scf_block(settings.scf_max_iterations).rstrip())
    if relativity["element_basis"]:
        definitions = [
            f'  NewGTO {element} "{basis}" end' for element, basis in sorted(relativity["element_basis"].items())
        ]
        orca_input.add_arbitrary_string("%basis\n" + "\n".join(definitions) + "\nend")
    if settings.scan is not None:
        orca_input.add_arbitrary_string(settings.scan.orca_block())
    return orca_input.format_before_coords() + geometry.format_orca() + "\n" + orca_input.format_after_coords()


def prepare_job(job_dir: Path, atoms: list[Atom], source: Path, settings: OrcaSettings) -> dict[str, object]:
    numbers = atomic_numbers(atoms)
    settings.validate(numbers)
    relativity = settings.relativity(numbers)
    elements = [atom.element for atom in atoms]
    geometry = Structure.from_lists(
        elements,
        [atom.position_angstrom for atom in atoms],
        charge=settings.charge,
        multiplicity=settings.multiplicity,
    )
    input_text = _format_input(geometry, settings, relativity)

    job_dir = job_dir.resolve()
    if job_dir.exists():
        raise FileExistsError(f"job directory already exists: {job_dir}")
    job_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{job_dir.name}-", dir=job_dir.parent) as staging:
        staged = Path(staging)
        (staged / "job.inp").write_text(input_text, encoding="ascii")
        _write_json(
            staged / "atom-map.json",
            {
                "schema_version": 1,
                "qm_index_base": 0,
                "atoms": [
                    {"qm_index": index, "element": atom.element, "source": atom.source}
                    for index, atom in enumerate(atoms)
                ],
            },
        )
        _write_json(
            staged / "job.json",
            {
                "schema_version": 1,
                "source": str(source.resolve()),
                "source_sha256": _digest(source),
                "settings": asdict(settings),
                "relativity": relativity,
                "elements": elements,
                "geometry_sha256": fingerprint([asdict(atom) for atom in atoms]),
                "sha256": {name: _digest(staged / name) for name in ("job.inp", "atom-map.json")},
            },
        )
        staged.rename(job_dir)
    return {"job_dir": str(job_dir), "atoms": len(atoms), "input": "job.inp", "atom_map": "atom-map.json"}


def _orca_binary(executable: Path | None) -> Path:
    if executable is None:
        if not _PROJECT_ORCA.is_file():
            raise ValueError("set --orca or UNIPROTFF_ORCA to the executable path of ORCA 6.1.1 or later")
        executable = _PROJECT_ORCA
    binary = executable.expanduser().resolve(strict=True)
    for program in (binary, binary.with_name("orca_2json")):
        if not program.is_file() or not os.access(program, os.X_OK):
            raise ValueError(f"cannot execute {program}. Use the computational chemistry ORCA installation")
    return binary


def _execute(command: list[str], attempt: Path, name: str, timeout: float | None, env: dict[str, str]) -> None:
    logfile = attempt / name
    with logfile.open("wb") as stream, subprocess.Popen(
        command,
        cwd=attempt,
        stdout=stream,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    ) as process:
        try:
            exit_code = process.wait(timeout)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
    if exit_code != 0:
        raise RuntimeError(f"{Path(command[0]).name} exited with status {exit_code}. See {logfile}")


def _optional_thermochemistry(output: Output) -> bool:
    """Read OPI properties and tolerate ORCA roundoff only in its unused qvib field."""
    try:
        output.parse_property(do_create_property_json=False)
    except ValidationError as exc:
        errors = exc.errors()
        if not errors or any(
            len(error["loc"]) != 5 or error["loc"][0] != "geometries"
            or error["loc"][2] != "thermochemistry_energies" or error["loc"][-1] != "qvib"
            or error["type"] != "greater_than_equal"
            or not -1.0e-8 <= error["input"] < 0.0
            for error in errors
        ):
            raise
        for index in {error["loc"][1] for error in errors}:
            output.property_json_data["geometries"][index].pop("thermochemistry_energies")
        output.results_properties = PropertyResults(**output.property_json_data)
        return False
    return True


def _spin_diagnostic(path: Path, multiplicity: int) -> dict:
    observed = None
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if "Expectation value of <S**2>" in line:
                observed = float(line.rsplit(":", maxsplit=1)[-1].strip())
    spin = (multiplicity - 1) / 2
    ideal = spin * (spin + 1)
    return {
        "ideal_s_squared": ideal,
        "observed_s_squared": observed,
        "delta_s_squared": observed - ideal if observed is not None else None,
    }



def _verified_vibrations(hessian: Path, geometry: list[Atom], elements: list[str]) -> dict:
    h = read_orca_hessian(hessian)
    positions = np.array([atom.position_angstrom for atom in geometry])
    if (list(h.elements) != elements or [atom.element for atom in geometry] != elements
            or not np.isfinite(positions).all()):
        raise ValueError(f"ORCA Hessian or final geometry does not preserve the atom map: {hessian}")
    if not np.allclose(pdist(h.positions_angstrom), pdist(positions), rtol=0, atol=2.0e-4):
        raise ValueError(f"ORCA Hessian and final geometry belong to different coordinates: {hessian}")
    if not h.frequencies_cm1:
        raise ValueError(f"ORCA Hessian has no vibrational frequency block: {hessian}")
    return h.vibrational_summary()


def _required_artifacts(task: str) -> list[str]:
    files = ["job.out", "job.gbw", "job.property.json", "final.xyz"]
    if task in ("opt-freq", "freq"):
        files.append("job.hess")
    elif task == "esp":
        files.extend(("esp.json", "esp-grid.dat", "esp-vpot.dat", "job.densities"))
    elif task in ("scan", "cmap-scan"):
        files.extend(("scan.json" if task == "scan" else "cmap.json", "job.relaxscanact.dat", "job.allxyz"))
    return files


def _collect(
    job_dir: Path, attempt: Path, binary: Path, manifest: dict,
    env: dict[str, str], checkpoint: str | None = None,
) -> dict[str, object]:
    output = Output("job", working_dir=attempt)
    settings = manifest["settings"]
    if not output.terminated_normally() or not output.scf_converged():
        raise RuntimeError(f"ORCA did not terminate with a converged SCF. See {attempt / 'job.out'}")
    task = settings["task"]
    optimize = task in ("opt", "opt-freq", "scan", "cmap-scan", "cmap-point")
    if optimize and checkpoint is None and not output.geometry_optimization_converged():
        raise RuntimeError(f"ORCA geometry optimization did not converge. See {attempt / 'job.out'}")

    _execute([str(binary.with_name("orca_2json")), "job", "-property"], attempt, "orca_2json.log", 60, env)
    thermo_valid = _optional_thermochemistry(output)
    energy = output.get_final_energy()
    geometry = output.get_structure()
    if energy is None or not isfinite(energy) or geometry is None:
        raise RuntimeError(f"ORCA properties are missing the final energy or geometry: {attempt}")
    if [atom.element.value for atom in geometry.atoms] != manifest["elements"]:
        raise RuntimeError("the ORCA result does not preserve the input element order")
    if output.get_charge() != settings["charge"] or output.get_mult() != settings["multiplicity"]:
        raise RuntimeError("the ORCA result charge or multiplicity differs from the input")

    (attempt / "final.xyz").write_text(geometry.to_xyz_block(), encoding="ascii")
    files = [*_required_artifacts(task), "job.inp"]
    frequency = task in ("opt-freq", "freq")
    if task == "esp":
        converter = binary.with_name("orca_vpot")
        grid = build_esp_grid(geometry)
        write_vpot_grid(attempt / "esp-grid.dat", grid)
        _execute(
            [str(converter), "job.gbw", "job.scfp", "esp-grid.dat", "esp-vpot.dat"],
            attempt,
            "orca_vpot.log",
            None,
            env,
        )
        _write_json(attempt / "esp.json", read_esp(attempt / "esp-vpot.dat", geometry, grid))
    if task == "scan":
        specification = settings["scan"]
        scan = DihedralScan(tuple(specification["atoms"]), tuple(specification["angles_degrees"]))
        _write_json(attempt / "scan.json", read_dihedral_scan(attempt, scan, manifest["elements"]))
    elif task == "cmap-scan":
        specification = settings["scan"]
        scan = CmapScan(
            tuple(tuple(atoms) for atoms in specification["torsions"]),
            tuple(specification["phi_degrees"]), tuple(specification["psi_degrees"]),
        )
        _write_json(attempt / "cmap.json", {
            **read_cmap_scan(attempt, scan, manifest["elements"]),
            "qm_settings": settings, "scalar_relativity": manifest["relativity"],
        })
    artifacts = {name: str((attempt / name).relative_to(job_dir)) for name in files}
    hashes = artifact_digests(job_dir, artifacts.values())
    vibrations = None
    ir_modes = {}
    if frequency:
        vibrations = _verified_vibrations(
            attempt / "job.hess", load_xyz(attempt / "final.xyz"), manifest["elements"],
        )
        ir_modes = output.get_ir() or {}
    return {
        "schema_version": 1,
        "orca_executable": str(binary),
        "orca_version": output.results_properties.calculation_status.version,
        "job_sha256": _digest(job_dir / "job.json"),
        "attempt": attempt.name,
        "settings": settings,
        "energy_hartree": energy,
        "spin_diagnostic": _spin_diagnostic(attempt / "job.out", settings["multiplicity"]),
        "geometry_optimization_converged": True if optimize else None,
        "optimized_geometry_checkpoint": checkpoint,
        "ir_wavenumbers_cm-1": [mode.wavenumber for mode in ir_modes.values()],
        "artifacts": artifacts,
        "artifact_sha256": hashes,
        "vibrations": vibrations,
        "quality_notes": [] if thermo_valid else [
            "ORCA emitted an invalid optional qvib near zero. Geometry, energy and vibrations were validated independently."
        ],
    }


def _checked_result(job_dir: Path, path: Path, manifest: dict) -> dict | None:
    if not path.is_file():
        return None
    try:
        result = _read_json(path)
        if result.get("job_sha256") != _digest(job_dir / "job.json"):
            return None
        artifacts = result["artifacts"]
        task = manifest["settings"]["task"]
        if (not isinstance(artifacts, dict) or not set(_required_artifacts(task)) <= artifacts.keys()
                or not isfinite(result["energy_hartree"])):
            return None
        hashes = artifact_digests(job_dir, artifacts.values())
        if "artifact_sha256" in result and hashes != result["artifact_sha256"]:
            return None
        if task in ("freq", "opt-freq"):
            result["vibrations"] = _verified_vibrations(
                job_dir / artifacts["job.hess"],
                load_xyz(job_dir / artifacts["final.xyz"]),
                manifest["elements"],
            )
        result["artifact_sha256"] = hashes
        return result
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _needs_minimum(manifest: dict, result: dict) -> bool:
    return (
        manifest["settings"]["task"] == "opt-freq"
        and result["vibrations"]["status"] != "minimum"
    )


def _recover_stationary_point(
    job_dir: Path, manifest: dict, stationary: dict, executable: Path | None,
    *, timeout: float | None, retries: int, slurm: SlurmOptions | None, recover: bool,
) -> dict:
    attempt = job_dir / stationary["artifacts"]["job.hess"]
    vibrations = stationary["vibrations"]
    record_path = attempt.parent / "minimum-recovery.json"
    record = {"schema_version": 1, "vibrations": vibrations, "branches": []}
    if not recover:
        _write_json(record_path, {**record, "status": "no_verified_minimum"})
        raise MinimumNotFound(f"ORCA did not verify a local minimum ({vibrations['status']}). See {record_path}")
    mode = min(vibrations["imaginary_modes"], key=lambda item: item["frequency_cm1"], default=None)
    hessian = read_orca_hessian(attempt)
    trials = []
    if mode is None or mode["frequency_cm1"] >= _SOFT_IMAGINARY_CM1:
        trials.append(("tight", hessian.positions_angstrom))
    if mode is not None:
        offset = read_orca_normal_mode(attempt, len(hessian.elements), mode["index"])
        offset *= _RECOVERY_DISPLACEMENT_ANGSTROM / np.linalg.norm(offset, axis=1).max()
        trials.extend((
            ("plus", hessian.positions_angstrom + offset),
            ("minus", hessian.positions_angstrom - offset),
        ))
    atom_map = _read_json(job_dir / "atom-map.json")["atoms"]
    settings = replace(OrcaSettings(**manifest["settings"]), tight_optimization=True)
    binary = executable or Path(stationary["orca_executable"])
    record.update(
        source_hessian=str(attempt.relative_to(job_dir)), source_hessian_sha256=_digest(attempt),
        mode=mode, maximum_atom_displacement_angstrom=_RECOVERY_DISPLACEMENT_ANGSTROM if mode else 0.0,
    )

    accepted = []
    for label, positions in trials:
        branch = attempt.parent / "mode-followup" / label
        atoms = [
            Atom(element, tuple(position), entry["source"])
            for element, position, entry in zip(hessian.elements, positions, atom_map, strict=True)
        ]
        if not branch.exists():
            prepare_job(branch, atoms, attempt, settings)
        else:
            prepared = _read_json(branch / "job.json")
            if (
                prepared["source_sha256"] != record["source_hessian_sha256"]
                or prepared["geometry_sha256"] != fingerprint([asdict(atom) for atom in atoms])
                or fingerprint(asdict(OrcaSettings(**prepared["settings"]))) != fingerprint(asdict(settings))
            ):
                raise ValueError(f"ORCA mode-followup inputs changed in {branch}")
        state = {"direction": label, "directory": str(branch.relative_to(job_dir)), "status": "running"}
        record["branches"].append(state)
        _write_json(record_path, {**record, "status": "searching"})
        try:
            result = run_job(
                branch, binary, timeout=timeout, retries=retries, slurm=slurm, _recover_minimum=False,
            )
        except SlurmPending:
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            state.update(status="failed", error=str(exc))
        else:
            state.update(
                status="minimum", energy_hartree=result["energy_hartree"], vibrations=result["vibrations"],
            )
            accepted.append((branch, result))
        _write_json(record_path, {**record, "status": "searching"})
        if label == "tight" and accepted:
            break

    if not accepted:
        _write_json(record_path, {**record, "status": "no_verified_minimum"})
        raise MinimumNotFound(f"ORCA found no local minimum after automatic reoptimization. See {record_path}")
    branch, best = min(accepted, key=lambda trial: trial[1]["energy_hartree"])
    artifacts = {
        name: str((branch / relative).relative_to(job_dir))
        for name, relative in best["artifacts"].items()
    }
    _write_json(record_path, {**record, "status": "minimum", "selected": branch.name})
    artifacts["minimum-recovery.json"] = str(record_path.relative_to(job_dir))
    published = {
        **best, "job_sha256": _digest(job_dir / "job.json"),
        "attempt": str((branch / "attempts" / best["attempt"]).relative_to(job_dir / "attempts")),
        "artifacts": artifacts, "artifact_sha256": artifact_digests(job_dir, artifacts.values()),
        "minimum_recovery": str(record_path.relative_to(job_dir)),
    }
    published.pop("reused", None)
    _write_json(job_dir / "result.json", published)
    return {**published, "reused": False}


def _unfinished_slurm(attempts: list[Path]) -> tuple[Path, dict] | None:
    for attempt in reversed(attempts):
        status = attempt / "attempt.json"
        if (attempt / "slurm.json").is_file() and status.is_file():
            record = _read_json(status)
            if record["status"] in ("running", "submitted"):
                return attempt, record
    return None


def _frequency_checkpoint(previous: list[Path], manifest: dict) -> tuple[Path, str] | None:
    settings = manifest["settings"]
    if settings["task"] != "opt-freq":
        return None
    for attempt in reversed(previous):
        log, xyz = attempt / "job.out", attempt / "job.xyz"
        if not log.is_file() or not xyz.is_file():
            continue
        with log.open(encoding="utf-8", errors="replace") as stream:
            converged = any("THE OPTIMIZATION HAS CONVERGED" in line for line in stream)
        if not converged:
            continue
        try:
            atoms = load_xyz(xyz)
            numbers = atomic_numbers(atoms)
        except (OSError, TypeError, ValueError):
            continue
        if [atom.element for atom in atoms] != manifest["elements"]:
            continue
        frequency = replace(OrcaSettings(**settings), task="freq")
        geometry = Structure.from_lists(
            manifest["elements"], [atom.position_angstrom for atom in atoms],
            charge=frequency.charge, multiplicity=frequency.multiplicity,
        )
        relativity = manifest.get("relativity") or frequency.relativity(numbers)
        return xyz, _format_input(geometry, frequency, relativity)
    return None


def _run_attempt(
    job_dir: Path,
    attempt: Path,
    binary: Path,
    manifest: dict,
    *,
    timeout: float | None,
    slurm: SlurmOptions | None,
    checkpoint: str | None,
    scf_recovery: dict | None,
) -> dict[str, object]:
    env = {**os.environ, "PATH": f"{binary.parent}{os.pathsep}{os.environ.get('PATH', '')}"}
    state = {
        "schema_version": 1,
        "orca_executable": str(binary),
        "executor": "slurm" if slurm is not None else "local",
        "status": "running",
        "optimized_geometry_checkpoint": checkpoint,
        "effective_input_sha256": _digest(attempt / "job.inp"),
        "scf_recovery": scf_recovery,
    }
    status_path = attempt / "attempt.json"
    _write_json(status_path, state)
    try:
        scheduler_id = None
        if slurm is None:
            _execute([str(binary), "job.inp"], attempt, "job.out", timeout, env)
        else:
            scheduler_id = run_slurm(
                attempt,
                binary,
                nprocs=manifest["settings"]["nprocs"],
                memory_mib_per_core=manifest["settings"]["memory_mib_per_core"],
                timeout=timeout,
                options=slurm,
            )
        result = _collect(job_dir, attempt, binary, manifest, env, checkpoint)
    except subprocess.TimeoutExpired as exc:
        _write_json(status_path, {**state, "status": "failed", "error": str(exc)})
        raise RuntimeError(f"ORCA operation timed out after {exc.timeout} seconds. See {attempt}") from exc
    except (SlurmPending, KeyboardInterrupt) as exc:
        can_reattach = slurm is not None and (attempt / "slurm.json").is_file()
        _write_json(status_path, {**state, "status": "submitted" if can_reattach else "interrupted", "error": str(exc)})
        raise
    except Exception as exc:
        scf_failed = _failed_scf(attempt / "job.out")
        _write_json(status_path, {
            **state, "status": "failed", "error": str(exc),
            "failure_kind": "scf_nonconvergence" if scf_failed else "execution_or_validation",
        })
        if scf_failed:
            raise ScfNotConverged(str(exc)) from exc
        raise
    if scf_recovery is not None:
        result["scf_recovery"] = scf_recovery
    if scheduler_id is not None:
        result["slurm_job_id"] = scheduler_id
    if _needs_minimum(manifest, result):
        _write_json(attempt / "stationary-result.json", result)
        status = "unverified_minimum"
    else:
        _write_json(job_dir / "result.json", result)
        status = "succeeded"
    _write_json(status_path, {**state, "status": status, "slurm_job_id": scheduler_id})
    return {**result, "reused": False}


def run_job(
    job_dir: Path,
    executable: Path | None,
    *,
    timeout: float | None = None,
    rerun: bool = False,
    retries: int = 0,
    slurm: SlurmOptions | None = None,
    _recover_minimum: bool = True,
) -> dict[str, object]:
    if timeout is not None and (not isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be a positive number of seconds")
    if not isinstance(retries, int) or retries < 0:
        raise ValueError("retries must be a nonnegative integer")
    job_dir = job_dir.resolve(strict=True)
    with (job_dir / "run.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"an ORCA attempt is already running in {job_dir}") from exc
        manifest = _read_json(job_dir / "job.json")
        for name in ("job.inp", "atom-map.json"):
            if manifest.get("sha256", {}).get(name) != _digest(job_dir / name):
                raise ValueError(f"{name} differs from the prepared job. Prepare a new job directory")

        attempt_root = job_dir / "attempts"
        previous = []
        if attempt_root.is_dir():
            previous = sorted(
                (path for path in attempt_root.iterdir() if path.is_dir() and path.name.isdecimal()),
                key=lambda path: int(path.name),
            )
        resumable = _unfinished_slurm(previous)
        follow_up = dict(timeout=timeout, retries=retries, slurm=slurm, recover=_recover_minimum)
        if resumable is None and not rerun:
            result_path = job_dir / "result.json"
            cached = _checked_result(job_dir, result_path, manifest)
            if cached is not None:
                if not _needs_minimum(manifest, cached):
                    if "artifact_sha256" not in _read_json(result_path):
                        _write_json(result_path, cached)
                    return {**cached, "reused": True}
                _write_json(result_path, {**cached, "accepted": False})
                return _recover_stationary_point(job_dir, manifest, cached, executable, **follow_up)
            for old in reversed(previous):
                stationary = _checked_result(job_dir, old / "stationary-result.json", manifest)
                if stationary is not None:
                    return _recover_stationary_point(job_dir, manifest, stationary, executable, **follow_up)
        attempt = None
        checkpoint = None
        scf_recovery = None
        if resumable is not None:
            if slurm is None:
                raise SlurmPending("the job has a persisted Slurm submission. Reattach with --executor slurm")
            attempt, status = resumable
            checkpoint = status.get("optimized_geometry_checkpoint")
            scf_recovery = status.get("scf_recovery")
            if (
                status.get("effective_input_sha256")
                and status["effective_input_sha256"] != _digest(attempt / "job.inp")
            ):
                raise ValueError(f"reattachment cannot verify the submitted input in {attempt}")
            original_executable = Path(status["orca_executable"])
            if executable is not None and executable.resolve() != original_executable:
                raise ValueError("reattachment requires the original ORCA executable")
            executable = original_executable
        binary = _orca_binary(executable)
        attempt_root.mkdir(exist_ok=True)
        next_attempt = int(previous[-1].name) + 1 if previous else 1
        solver_steps = () if "xtb" in manifest["settings"]["method"].casefold() else _SCF_RECOVERY_STEPS
        recovery_index = scf_recovery["step"] if scf_recovery else 0
        ordinary_retries = retries
        while True:
            if attempt is None:
                restart = _frequency_checkpoint(previous, manifest) if not rerun else None
                if restart is None:
                    checkpoint = None
                    contents = (job_dir / "job.inp").read_text(encoding="ascii")
                else:
                    source, contents = restart
                    checkpoint = str(source.relative_to(job_dir))
                if scf_recovery is not None:
                    contents = _scf_recovery_input(contents, scf_recovery)
                attempt = attempt_root / f"{next_attempt:04d}"
                next_attempt += 1
                attempt.mkdir()
                (attempt / "job.inp").write_text(contents, encoding="ascii")
                previous.append(attempt)
            try:
                result = _run_attempt(
                    job_dir, attempt, binary, manifest, timeout=timeout, slurm=slurm,
                    checkpoint=checkpoint, scf_recovery=scf_recovery,
                )
            except SlurmPending:
                raise
            except (OSError, RuntimeError, ValueError) as exc:
                if isinstance(exc, ScfNotConverged) and recovery_index < len(solver_steps):
                    keyword, max_iterations = solver_steps[recovery_index]
                    recovery_index += 1
                    scf_recovery = {
                        "step": recovery_index, "trigger_attempt": attempt.name,
                        "keyword": keyword, "max_iterations": max_iterations,
                    }
                elif ordinary_retries:
                    ordinary_retries -= 1
                else:
                    raise
                attempt = None
                continue
            if _needs_minimum(manifest, result):
                return _recover_stationary_point(job_dir, manifest, result, binary, **follow_up)
            return result
