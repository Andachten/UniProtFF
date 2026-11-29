"""Discover and configure local tools used by the computational workflows."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .storage import artifact_lock, read_json, write_json
from .workspace import project_root


@dataclass(frozen=True)
class Tool:
    description: str
    env: str
    local: str
    commands: tuple[str, ...] = ()
    files: tuple[str, ...] = ()


TOOLS = {
    "gromacs": Tool("GROMACS 2026.4 gmx executable", "UNIPROTFF_GMX",
                     ".local/gromacs-2026.4/bin/gmx", ("gmx",)),
    "orca": Tool("ORCA executable next to orca_2json", "UNIPROTFF_ORCA",
                 ".local/orca-6.1.1/orca", ("orca",)),
    "amber": Tool("Amber 26 pmemd executable for energy parity", "UNIPROTFF_PMEMD",
                  ".local/bin/pmemd26", ("pmemd26", "pmemd")),
    "ambertools": Tool("AmberTools 26 installation directory", "UNIPROTFF_AMBERTOOLS_HOME",
                       ".local/ambertools-26", files=("bin/tleap", "bin/cpptraj", "bin/antechamber", "bin/parmchk2")),
    "charmm-toppar": Tool("CHARMM toppar directory", "UNIPROTFF_CHARMM_TOPPAR",
                          "downloads/forcefields/charmm-feb26/toppar",
                          files=("top_all36_prot.rtf", "par_all36m_prot.prm", "toppar_water_ions.str")),
    "psfgen": Tool("Python executable with PSFGen installed", "UNIPROTFF_PSFGEN_PYTHON",
                    ".local/psfgen-1.0.5/bin/python"),
    "ccd": Tool("Chemical Component Dictionary CIF file or directory", "UNIPROTFF_CCD", "downloads/ccd"),
}


def config_file() -> Path:
    return project_root() / "uniprotff-config.json"


def read_tool_settings() -> dict[str, str]:
    path = config_file()
    if not path.exists():
        return {}
    settings = read_json(path).get("tools")
    if not isinstance(settings, dict) or any(
        name not in TOOLS or not isinstance(value, str) or not value.strip()
        for name, value in settings.items()
    ):
        raise ValueError(f"invalid external tool settings in {path}")
    return settings


def _absolute(path: str | Path, base: Path) -> Path:
    return Path(os.path.abspath(base / Path(path).expanduser()))


def configured_tool(name: str, settings: Mapping[str, str] | None = None) -> tuple[Path, str] | None:
    if value := os.environ.get(TOOLS[name].env):
        return _absolute(value, Path.cwd()), "environment"
    if settings is None:
        settings = read_tool_settings()
    if value := settings.get(name):
        return _absolute(value, config_file().parent), "config"
    return None


def _path_problem(name: str, path: Path) -> str | None:
    if name == "ccd":
        return None if path.is_dir() or path.is_file() else f"CCD file or directory missing at {path}"
    if members := TOOLS[name].files:
        missing = [str(path / member) for member in members if not (path / member).is_file()]
        return f"missing {', '.join(missing)}" if missing else None
    if not path.is_file() or not os.access(path, os.X_OK):
        return f"executable missing at {path}"
    if name == "orca":
        binary = path.resolve()
        suffix = ".exe" if binary.suffix.casefold() == ".exe" else ""
        companion = binary.with_name("orca_2json" + suffix)
        if not companion.is_file() or not os.access(companion, os.X_OK):
            return f"ORCA companion executable missing at {companion}"
    return None


def select_tool(
    name: str, explicit: Path | None = None, *, gpu: bool = False, settings: Mapping[str, str] | None = None,
) -> tuple[Path, str]:
    if explicit is not None:
        return _absolute(explicit, Path.cwd()), "argument"
    if configured := configured_tool(name, settings):
        return configured
    tool = TOOLS[name]
    local = Path(".local/gromacs-2026.4-cuda/bin/gmx" if name == "gromacs" and gpu else tool.local)
    if os.name == "nt" and (tool.commands or name == "psfgen"):
        local = local.with_suffix(".exe")
    root = project_root()
    roots = (Path.cwd(), root) if name in {"gromacs", "amber"} else (root,)
    for directory in roots:
        candidate = directory / local
        if _path_problem(name, candidate) is None:
            return candidate, "project"
    for command in tool.commands:
        if found := shutil.which(command):
            candidate = Path(found).absolute()
            if _path_problem(name, candidate) is None:
                return candidate, "PATH"
    if name == "ambertools" and (home := os.environ.get("AMBERHOME")):
        candidate = _absolute(home, Path.cwd())
        if _path_problem(name, candidate) is None:
            return candidate, "AMBERHOME"
    if name == "psfgen" and find_spec("psfgen") is not None:
        return Path(sys.executable), "active Python"
    return root / local, "default"


def tool_path(name: str, explicit: Path | None = None, *, gpu: bool = False) -> Path:
    return select_tool(name, explicit, gpu=gpu)[0]


def validate_tool(name: str, path: Path, *, probe: bool = False) -> dict:
    if problem := _path_problem(name, path):
        raise ValueError(f"{problem}. Set it with uniprotff config set {name} PATH")
    if probe and name == "gromacs":
        from .simulation import gromacs_version

        version = gromacs_version(path)
        line = next(line for line in version.splitlines() if "GROMACS version:" in line)
        return {"version": line.rsplit(":", 1)[-1].strip()}
    if probe and name == "psfgen":
        result = subprocess.run(
            [str(path), "-c", "from psfgen import PsfGen"], capture_output=True, text=True, timeout=15,
        )
        if result.returncode:
            detail = result.stderr.strip().splitlines()
            failure = f" ({detail[-1]})" if detail else ""
            raise ValueError(f"{path} cannot import PSFGen{failure}")
    return {}


def inspect_tool(name: str, settings: Mapping[str, str], *, probe: bool = False) -> dict:
    path, source = select_tool(name, settings=settings)
    report = {"path": str(path), "source": source, "saved": settings.get(name)}
    try:
        info = validate_tool(name, path, probe=probe)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {**report, "status": "unavailable", "detail": str(exc)}
    status = "ready" if probe and name in {"gromacs", "psfgen"} else "found"
    return {**report, "status": status, **info}


def validated_input(name: str, value: str) -> Path:
    path = _absolute(value, Path.cwd())
    if not path.exists() and (TOOLS[name].commands or name == "psfgen"):
        if found := shutil.which(value):
            path = Path(found).absolute()
    validate_tool(name, path, probe=True)
    return path


def write_tool_settings(changes: Mapping[str, Path | None]) -> None:
    if not changes:
        return
    path = config_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with artifact_lock(path.with_suffix(".lock")):
        settings = read_tool_settings()
        for name, target in changes.items():
            if target is None:
                settings.pop(name, None)
            else:
                settings[name] = str(target.relative_to(path.parent) if target.is_relative_to(path.parent) else target)
        write_json(path, {"schema_version": 1, "tools": dict(sorted(settings.items()))})


def tool_report() -> dict:
    settings = read_tool_settings()
    return {"config": str(config_file()), "tools": {name: inspect_tool(name, settings) for name in TOOLS}}


def configure_interactively() -> None:
    settings = read_tool_settings()
    changes = {}
    print(f"External tool configuration in {config_file()}")
    print("Press Enter to keep the current setting or type - to clear a saved path.")
    print("Set only the tools you use. Paths are checked before saving.")
    for name, tool in TOOLS.items():
        info = inspect_tool(name, settings)
        print(f"\n{tool.description}")
        if info["status"] == "found" or info["source"] != "default":
            print(f"  Current {info['path']} ({info['source']})")
        if info["source"] == "environment":
            print(f"  {tool.env} overrides the saved path.")
        while True:
            try:
                value = input(f"  {name} path ").strip()
            except EOFError:
                return
            if not value:
                break
            if value == "-":
                changes[name] = None
                break
            try:
                changes[name] = validated_input(name, value)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                print(f"  {exc}", file=sys.stderr)
            else:
                break
    write_tool_settings(changes)


def tool_report_text(report: dict) -> str:
    lines = [f"Config         {report['config']}"]
    for name, entry in report["tools"].items():
        location = entry["path"] if entry["status"] == "found" or entry["source"] != "default" else ""
        lines.append(f"{name:<14} {entry['status']}" + (f"  {location} ({entry['source']})" if location else ""))
        if entry["source"] == "environment" and entry["saved"]:
            lines.append(f"               saved {entry['saved']} (overridden by {TOOLS[name].env})")
        if location and entry["status"] == "unavailable":
            lines.append(f"               {entry['detail']}")
    return "\n".join(lines)
