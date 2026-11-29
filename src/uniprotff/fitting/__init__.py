"""Fit transferable parameter patches from mapped ORCA data and parent references."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isclose
from pathlib import Path
from typing import Any

from ..cluster_identity import cluster_binding
from ..qm_identity import restore_legacy_esp
from .bonded import OrcaHessian, bond_graph, fit_bonded, read_orca_hessian
from .common import DocumentInput, document, sequence, values
from .diagnostics import fit_quality_report
from .electrostatics import fit_charges, reference_nbfix, reference_nonbonded
from .profiles import fit_cmaps, fit_torsions

__all__ = ["OrcaHessian", "fit_cluster", "read_orca_hessian"]

_FORCEFIELDS = {
    "amber19sb": "amber19sb",
    "amberff19sb": "amber19sb",
    "ff19sb": "amber19sb",
    "charmm36m": "charmm36m",
}
_WATER_MODELS = {
    "amber19sb": "opc",
    "charmm36m": "charmm-tip3p",
}
_WATER_ALIASES = {
    "opc": "opc",
    "charmmtip3p": "charmm-tip3p",
    "charmmmodifiedtip3p": "charmm-tip3p",
    "tip3pcharmm": "charmm-tip3p",
    "mtip3p": "charmm-tip3p",
}


def _label(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("force field and water model names must be strings")
    return value.casefold().replace("-", "").replace("_", "").replace(" ", "")


def _family(name: str) -> str:
    try:
        return _FORCEFIELDS[_label(name)]
    except KeyError as exc:
        raise ValueError(f"unsupported parent force field {name!r}. Use amber19sb or charmm36m") from exc


def _check_reference(reference: Mapping[str, Any], family: str, water_model: str) -> None:
    if "forcefield" in reference and _family(reference["forcefield"]) != family:
        raise ValueError(f"reference parent force field differs from {family}")
    if "water_model" in reference and _WATER_ALIASES.get(_label(reference["water_model"])) != water_model:
        raise ValueError(f"{family} expects water_model {water_model!r} in a force-field reference")
    water_targets = sequence(reference.get("water_targets", []), "reference water_targets")
    if water_targets:
        if family != "charmm36m" or "water_model" not in reference:
            raise ValueError("water-interaction calibration requires a CHARMM36m reference declaring water_model 'charmm-tip3p'")
        for target in water_targets:
            if not isinstance(target, Mapping):
                raise ValueError("reference water_targets must contain objects")
            target_water = target.get("water_model", water_model)
            if _WATER_ALIASES.get(_label(target_water)) != water_model:
                raise ValueError("water calibration target declares a different water model")


def _documents(items: Sequence[DocumentInput], label: str) -> list[dict]:
    return [document(item, label) for item in sequence(items, label)]


def fit_cluster(
    cluster: Mapping[str, Any],
    *,
    forcefield: str = "amber19sb",
    hessian_path: str | Path | None = None,
    esp_paths: Sequence[DocumentInput] = (),
    scan_paths: Sequence[DocumentInput] = (),
    cmap_paths: Sequence[DocumentInput] = (),
    reference: DocumentInput | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable patch using zero-based QM cluster indices.

    ESP, scan, CMAP and reference inputs may be paths to JSON objects or decoded
    mappings. A scan baseline must use the matched geometry with the term being
    replaced excluded. Per-term units are carried in the names of the output
    fields. Bond and angle curvatures use E = 1/2 k (x - x0)^2.
    """
    if not isinstance(cluster, Mapping) or cluster.get("schema_version", 1) != 1:
        raise ValueError("unsupported QM cluster schema")
    atoms = sequence(cluster.get("atoms"), "QM cluster atoms")
    if not atoms or any(
        not isinstance(atom, Mapping)
        or not isinstance(atom.get("element"), str)
        or not atom["element"].strip()
        for atom in atoms
    ):
        raise ValueError("the QM cluster needs atoms with element and position_angstrom fields")
    elements = tuple(atom["element"].strip().capitalize() for atom in atoms)
    positions = values([atom.get("position_angstrom") for atom in atoms], (len(atoms), 3), "QM cluster positions")
    if not isinstance(cluster.get("fit_targets", {}), Mapping):
        raise ValueError("cluster fit_targets must be an object")
    bonds, neighbors = bond_graph(cluster, len(atoms))

    family = _family(forcefield)
    water_model = _WATER_MODELS[family]
    parent = {} if reference is None else document(reference, "force-field reference")
    _check_reference(parent, family, water_model)
    nonbonded = reference_nonbonded(parent, len(atoms))
    nbfix = reference_nbfix(parent)
    conformers = []
    for item in sequence(esp_paths, "ESP data"):
        conformer = document(item, "ESP data")
        if "elements" not in conformer and not isinstance(item, Mapping):
            conformer = restore_legacy_esp(Path(item), cluster)
        conformers.append(conformer)
    scans = _documents(scan_paths, "torsion scan")
    maps = _documents(cmap_paths, "CMAP surface")
    if not any((hessian_path, conformers, scans, maps, nonbonded, nbfix, parent.get("water_targets"))):
        raise ValueError("supply an ORCA Hessian, ESP, scan, CMAP, water targets, or typed nonbonded reference")

    diagnostics: dict[str, Any] = {}
    patch: dict[str, Any] = {
        "schema_version": 1,
        "forcefield": family,
        "water_model": water_model,
        "cluster_binding": cluster_binding(cluster),
        "bonds": [],
        "angles": [],
        "torsions": [],
        "cmaps": [],
        "charges": [],
        "nonbonded": [nonbonded[index] for index in sorted(nonbonded)],
        "diagnostics": diagnostics,
        "provenance": {"reference": parent.get("source"), "cluster": cluster.get("source")},
    }
    from ..protonation import cluster_microstate_records

    if microstates := cluster_microstate_records(cluster):
        patch["provenance"]["microstates"] = microstates
    if "source_files" in parent:
        patch["provenance"]["reference_files"] = parent["source_files"]
    if nbfix:
        patch["nbfix"] = [nbfix[pair] for pair in sorted(nbfix)]
        xml_limits = [
            list(pair) for pair, term in sorted(nbfix.items())
            if not isclose(term["epsilon_kcal_mol"], term["epsilon_14_kcal_mol"], abs_tol=1e-12)
            or (
                term["epsilon_kcal_mol"] > 0
                and not isclose(term["sigma_angstrom"], term["sigma_14_angstrom"], abs_tol=1e-10)
            )
        ]
        diagnostics["nonbonded"] = {
            "source": "typed pair LJ references",
            "nbfix_count": len(nbfix),
            "distinct_pair_14_requiring_native_representation": xml_limits,
        }
    if hessian_path is not None:
        hessian = read_orca_hessian(hessian_path)
        stationarity = hessian.vibrational_summary()
        if hessian.frequencies_cm1 and stationarity["status"] != "minimum":
            raise ValueError(
                f"ORCA Hessian is unsuitable for a local force-field minimum "
                f"({stationarity['status']}, lowest mode {stationarity['lowest_frequency_cm1']} cm^-1). "
                f"See {hessian_path}."
            )
        diagnostics["hessian_stationarity"] = stationarity
        patch["bonds"], patch["angles"], diagnostics["bonded"] = fit_bonded(cluster, hessian, elements)
        patch["provenance"]["hessian"] = str(Path(hessian_path).resolve())
    if conformers or parent.get("water_targets"):
        patch["charges"], diagnostics["electrostatics"] = fit_charges(
            cluster, atoms, positions, neighbors, conformers, family, parent, nonbonded, nbfix
        )
    if scans:
        patch["torsions"], diagnostics["torsions"] = fit_torsions(scans, elements, bonds)
    if maps:
        from ..cmap_workflow import CmapGeometryError, cmap_baseline_sha256, cmap_geometry_quality

        for surface in maps:
            if "geometries_angstrom" in surface:
                integrity = cmap_geometry_quality(cluster, surface)
                if integrity["uncovered_points"]:
                    raise CmapGeometryError(integrity)
                surface["geometry_quality"] = integrity
            else:
                surface.pop("geometry_quality", None)
            if "baseline_sha256" in surface and surface["baseline_sha256"] != cmap_baseline_sha256(cluster, surface):
                raise ValueError("CMAP baseline checksum differs from its ordered poses, energies or parent")
            if "baseline_forcefield" in surface and _family(surface["baseline_forcefield"]) != family:
                raise ValueError("CMAP baseline force field differs from the requested parent")
            if "baseline_water_model" in surface and _WATER_ALIASES.get(
                _label(surface["baseline_water_model"])
            ) != water_model:
                raise ValueError("CMAP baseline water model differs from the requested parent")
        patch["cmaps"], diagnostics["cmaps"] = fit_cmaps(maps, elements, bonds)
    diagnostics["quality"] = fit_quality_report(cluster, patch)
    return patch
