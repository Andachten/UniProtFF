"""Local readiness checks for the installation and configured workflow engines."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import platform
import sys

from .external_tools import config_file, inspect_tool, read_tool_settings
from .model_assets import model_status
from .parameters import catalog_path, read_catalog
from .workspace import project_root, resource_path


def installed_version() -> str:
    try:
        return version("uniprotff")
    except PackageNotFoundError:
        return "source checkout"


def environment_report(require: list[str], *, verify: bool = False) -> dict:
    import openmm as mm
    from openmm import app

    root = project_root()
    features = {}
    try:
        path = catalog_path()
        entries = read_catalog(path)
        verified = sum(entry.verify() for entry in entries) if verify else None
        app.ForceField("amber19-all.xml", "amber19/opc.xml")
        app.ForceField("charmm36_2024.xml", "charmm36_2024/water.xml")
        features["core"] = {"status": "ready", "catalog": str(path), "entries": len(entries),
                            "verified_catalog_files": verified,
                            "openmm": mm.__version__,
                            "openmm_platforms": [mm.Platform.getPlatform(i).getName()
                                                 for i in range(mm.Platform.getNumPlatforms())]}
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        features["core"] = {"status": "unavailable", "detail": str(exc)}
    optional = [m for m in ("torch", "transformers", "safetensors", "pdbfixer") if find_spec(m) is None]
    for feature, family in (("gap", "esm2"), ("esmc", "esmc")):
        if optional:
            features[feature] = {"status": "missing_dependencies", "missing": optional,
                                 "detail": "install the UniProtFF wheel with the [gap] extra"}
        else:
            features[feature] = model_status(family, verify=verify)
            if features[feature]["status"] != "ready":
                features[feature]["detail"] = f"run uniprotff models {family} --download"
    settings = read_tool_settings()
    for name in ("gromacs", "orca", "amber", "ambertools", "ccd"):
        features[name] = inspect_tool(name, settings, probe=name == "gromacs")
    charmm = {name: inspect_tool(name, settings, probe=name == "psfgen") for name in ("charmm-toppar", "psfgen")}
    missing = [item for item in charmm.values() if item["status"] == "unavailable"]
    features["charmm-native"] = {
        "status": "unavailable" if missing else "found",
        "tools": charmm, "missing": [item["path"] for item in missing],
    }
    if missing:
        features["charmm-native"]["detail"] = missing[0]["detail"]
    failed = [name for name in dict.fromkeys(["core", *require])
              if features[name]["status"] not in {"ready", "found"}]
    return {"schema_version": 1, "version": installed_version(), "root": str(root), "config": str(config_file()),
            "resources": str(resource_path("parameters/catalog.json").parents[1]),
            "examples": str(resource_path("examples/ala-tripeptide.pdb").parent),
            "installation_guide": str(resource_path("docs/install.md")),
            "interpreter": sys.executable, "python": platform.python_version(), "platform": platform.platform(),
            "features": features, "unavailable_required": failed, "passed": not failed}


def report_text(report: dict) -> str:
    lines = [
        f"UniProtFF {report['version']} | Python {report['python']}",
        f"Workspace      {report['root']}", f"Config         {report['config']}", f"Examples       {report['examples']}",
        f"Install guide  {report['installation_guide']}",
    ]
    for name, result in report["features"].items():
        detail = result.get("detail") or result.get("path") or result.get("encoder") or result.get("catalog")
        lines.append(f"{name:<14} {result['status']}" + (f"  {detail}" if detail else ""))
    return "\n".join(lines)
