"""Locate installed companion data and the writable user workspace."""

from __future__ import annotations

from functools import cache
from importlib.metadata import PackageNotFoundError, distribution
import os
from pathlib import Path

from platformdirs import user_data_path


@cache
def installed_resources() -> Path | None:
    """Find the actual pip-installed data location, including user installs."""
    try:
        package = distribution("uniprotff")
    except PackageNotFoundError:
        return None
    suffix = ("share", "uniprotff", "parameters", "catalog.json")
    for entry in package.files or ():
        if entry.parts[-len(suffix):] == suffix:
            catalog = Path(package.locate_file(entry)).resolve()
            if catalog.is_file():
                return catalog.parents[1]
    return None


def project_root() -> Path:
    if configured := os.environ.get("UNIPROTFF_ROOT"):
        root = Path(configured).expanduser().resolve()
        if root.exists() and not root.is_dir():
            raise ValueError(f"UNIPROTFF_ROOT must be a directory: {root}")
        return root
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "pyproject.toml").is_file() and (checkout / "parameters/catalog.json").is_file():
        return checkout
    if installed_resources() is not None:
        return user_data_path("uniprotff", appauthor=False).resolve()
    return Path.cwd()


def resource_path(relative: str | Path) -> Path:
    """Prefer a workspace resource and fall back to the shipped copy."""
    candidate = project_root() / relative
    shipped = installed_resources()
    if candidate.exists() or shipped is None:
        return candidate
    return shipped / relative
