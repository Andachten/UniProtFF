"""Project-local, provenance-checked force-field parameter catalog."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

from .workspace import project_root, resource_path
from .storage import digest_file, read_json
from .topology import normalize_forcefield


_FILENAME = Path("parameters/catalog.json")
_IDENTIFIER = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_WATER = {"amber19sb": "OPC", "charmm36m": "CHARMM-modified TIP3P"}
_OPTIONAL_SINGLE_FILES = ("cluster", "parameters")


def catalog_path(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve(strict=True)
    if configured := os.environ.get("UNIPROTFF_PARAMETER_CATALOG"):
        return Path(configured).expanduser().resolve(strict=True)
    cwd = Path.cwd()
    directories = (cwd, *cwd.parents)
    if os.environ.get("UNIPROTFF_ROOT"):
        directories = (project_root(), *directories)
    for directory in directories:
        candidate = directory / _FILENAME
        if candidate.is_file():
            return candidate.resolve()
    shipped = resource_path(_FILENAME)
    if shipped.is_file():
        return shipped.resolve()
    raise FileNotFoundError("parameters/catalog.json not found. Install the UniProtFF wheel or pass --catalog PATH")


def _number(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True)
class ParameterEntry:
    root: Path
    record: dict[str, Any]

    @property
    def id(self) -> str:
        return self.record["id"]

    @property
    def family(self) -> str:
        return self.record["forcefield"]

    def files(self, role: str) -> tuple[Path, ...]:
        paths = []
        for item in self.record["files"].get(role, []):
            relative = Path(item["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"{self.id}: file {relative} must stay within the catalog directory")
            path = (self.root / relative).resolve(strict=True)
            if not path.is_relative_to(self.root) or not path.is_file():
                raise ValueError(f"{self.id}: file {path} must stay within the catalog directory")
            if digest_file(path) != item["sha256"]:
                raise ValueError(f"{self.id}: SHA-256 mismatch in {path}")
            paths.append(path)
        return tuple(paths)

    def verify(self) -> int:
        files = {role: self.files(role) for role in self.record["files"]}
        if "production_ns" in self.record:
            duration = self.record["production_ns"]
            for report in files["verification"]:
                result = read_json(report)
                if (result["elapsed_ns"] < duration
                    or result["checkpoint_time_ps"] < duration * 1000
                    or result["last_time_ps"] < duration * 1000):
                    raise ValueError(f"{self.id}: {report} does not verify {duration:g} ns of production")
        return sum(map(len, files.values()))

    def build_files(self, source: Path, model: int) -> dict[str, tuple[Path, ...]]:
        scope = self.record["scope"]
        if scope["kind"] == "reference":
            raise ValueError(f"{self.id}: this entry provides reference files and evidence; use params {self.id}")
        if scope["kind"] == "site" and (
            model != scope["model"] or digest_file(source) != scope["structure_sha256"]
        ):
            raise ValueError(f"{self.id}: this parameter set requires the registered structure and model {scope['model']}")
        return {role: self.files(role) for role in ("template", *_OPTIONAL_SINGLE_FILES)}


def _entry(path: Path, record: dict[str, Any]) -> ParameterEntry:
    identity = record["id"]
    if not isinstance(identity, str) or not _IDENTIFIER.fullmatch(identity):
        raise ValueError(f"invalid parameter ID {identity!r}")
    revision = record["revision"]
    if type(revision) is not int or revision < 1:
        raise ValueError(f"{identity}: revision must be a positive integer")
    family = normalize_forcefield(record["forcefield"])
    if record["water_model"] != _WATER[family]:
        raise ValueError(f"{identity}: water model does not match {family}")
    chemistry = record["chemical_state"]
    if not chemistry["label"] or not _number(chemistry["net_charge_e"]):
        raise ValueError(f"{identity}: chemical state needs a label and a finite net charge")
    if not record["source"]["description"]:
        raise ValueError(f"{identity}: provide the parameter source")
    kind = record["scope"]["kind"]
    if "ncaa_residues" in record["scope"]:
        codes = record["scope"]["ncaa_residues"]
        if (not isinstance(codes, list) or not codes or any(
            not isinstance(code, str) or not re.fullmatch(r"[A-Z0-9]{3,5}", code) for code in codes
        ) or len(set(codes)) != len(codes)):
            raise ValueError(f"{identity}: ncAA evidence needs unique wwPDB component codes")
    if kind not in {"component", "site", "reference"}:
        raise ValueError(f"{identity}: unrecognized scope {kind}")
    if kind == "site":
        scope = record["scope"]
        if not _SHA256.fullmatch(scope.get("structure_sha256", "")) or type(scope.get("model")) is not int or scope["model"] < 1:
            raise ValueError(f"{identity}: site parameters require the SHA-256 of the structure and the model number")
    files = record["files"]
    if not isinstance(files, dict) or not files:
        raise ValueError(f"{identity}: list at least one local file")
    for role, items in files.items():
        if not isinstance(items, list) or not items:
            raise ValueError(f"{identity}: {role} must be a nonempty file list")
        for item in items:
            if not item["path"] or not _SHA256.fullmatch(item.get("sha256", "")):
                raise ValueError(f"{identity}: each file needs a path and a SHA-256")
    workflow = record["scope"].get("native_workflow")
    if workflow is not None and (workflow != "amber-c-type-heme" or kind != "site" or family != "amber19sb"
                                 or len(files.get("electronic_state", ())) != 1
                                 or "template" in files or "parameters" in files):
        raise ValueError(f"{identity}: native c-type heme requires one site-specific electronic-state record")
    if kind != "reference" and workflow is None and not ("template" in files or "parameters" in files):
        raise ValueError(f"{identity}: buildable entries need a template or mapped parameters")
    if ("parameters" in files) != ("cluster" in files) or any(
        len(files.get(role, ())) > 1 for role in _OPTIONAL_SINGLE_FILES
    ):
        raise ValueError(f"{identity}: mapped parameters require exactly one parameter file and one cluster")
    if "production_ns" in record:
        ns = record["production_ns"]
        if not _number(ns) or ns <= 0 or "verification" not in files:
            raise ValueError(f"{identity}: a production duration requires a verification file")
    return ParameterEntry(path.parent, {**record, "forcefield": family})


def read_catalog(path: Path) -> list[ParameterEntry]:
    path = path.resolve(strict=True)
    entries = [_entry(path, record) for record in read_json(path)["entries"]]
    keys = {(entry.id, entry.family) for entry in entries}
    if len(keys) != len(entries):
        raise ValueError("the catalog must have at most one active revision for each ID and force field")
    return sorted(entries, key=lambda entry: (entry.id, entry.family))


def find_parameters(path: Path, identity: str | None, family: str | None) -> list[ParameterEntry]:
    family = normalize_forcefield(family) if family else None
    entries = [
        entry for entry in read_catalog(path)
        if (identity is None or entry.id == identity) and (family is None or entry.family == family)
    ]
    if not entries and identity:
        selection = f" in {family}" if family else ""
        raise ValueError(f"no entry for {identity}{selection} in {path}")
    return entries
