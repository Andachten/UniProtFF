"""Trace ORCA observations to their ordered cluster and electronic state."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from .cluster_identity import cluster_binding
from .storage import digest_file, fingerprint, read_json
from .structures import Atom


def cluster_atoms(cluster: Mapping) -> list[Atom]:
    try:
        return [
            Atom(
                atom["element"],
                tuple(atom["position_angstrom"]),
                {
                    **(atom.get("source") or {}),
                    "cluster_index": index,
                    "role": atom.get("role", "core"),
                    "name": atom.get("name"),
                },
            )
            for index, atom in enumerate(cluster["atoms"])
        ]
    except (KeyError, TypeError) as exc:
        raise ValueError("the QM workflow requires mapped cluster atoms with Cartesian coordinates") from exc


def qm_atom_map(atoms: list[Atom]) -> list[dict]:
    return [
        {"qm_index": index, "element": atom.element, "source": atom.source}
        for index, atom in enumerate(atoms)
    ]


def esp_identity(elements, positions, charge: int, multiplicity: int) -> dict:
    conformer = {
        "elements": [element.strip().capitalize() for element in elements],
        "positions_angstrom": [[float(x) for x in row] for row in positions],
        "charge": charge,
        "multiplicity": multiplicity,
    }
    return {**conformer, "conformer_sha256": fingerprint(conformer)}


def restore_legacy_esp(path: Path, cluster: Mapping) -> dict:
    """Read a legacy ESP only when its original job and ordered source can be verified."""
    path = path.resolve()
    message = (
        f"historical ESP at {path} lacks verifiable ordered atom and electronic-state evidence. "
        "Regenerate it with uniprotff qm, or provide the complete original ORCA archive"
    )
    if path.name != "esp.json" or len(path.parents) < 3 or not path.parent.name.isdecimal():
        raise ValueError(message)
    job = path.parents[2]
    if path.parent.parent.name != "attempts":
        raise ValueError(message)
    try:
        manifest_path = job / "job.json"
        map_path = job / "atom-map.json"
        manifest = read_json(manifest_path)
        result = read_json(job / "result.json")
        relative = str(path.relative_to(job))
        settings = manifest["settings"]
        payload = path.read_bytes()
        if (
            settings["task"] != "esp"
            or result["job_sha256"] != digest_file(manifest_path)
            or result["artifacts"]["esp.json"] != relative
            or result["artifact_sha256"][relative] != hashlib.sha256(payload).hexdigest()
            or manifest["sha256"]["atom-map.json"] != digest_file(map_path)
            or manifest["sha256"]["job.inp"] != digest_file(job / "job.inp")
        ):
            raise ValueError("the historical ESP or its recorded input changed")
        rows = read_json(map_path)["atoms"]
        if [row["element"] for row in rows] != manifest["elements"]:
            raise ValueError("historical ESP elements differ from its atom map")
        binding = {}
        if any("cluster_index" in row["source"] for row in rows):
            if rows != qm_atom_map(cluster_atoms(cluster)):
                raise ValueError("historical ESP ordered atom map differs from the cluster")
            archive = job.parents[2] if job.parent.parent.name == "conformers" else job.parent
            source = archive / Path(manifest["source"]).name
            if (
                source.suffix.lower() != ".json"
                or not source.resolve().is_relative_to(archive.resolve())
                or manifest["source_sha256"] != digest_file(source)
                or cluster_binding(read_json(source)) != cluster_binding(cluster)
            ):
                raise ValueError("historical ESP chemical graph differs from the cluster")
            binding["cluster_binding"] = cluster_binding(cluster)
        esp = json.loads(payload)
        if not isinstance(esp, dict) or esp.get("schema_version") != 1:
            raise ValueError("historical ESP has an unsupported schema")
        return {
            **esp,
            **esp_identity(manifest["elements"], esp["positions_angstrom"], settings["charge"], settings["multiplicity"]),
            **binding,
            "identity_source": "verified legacy ORCA archive",
        }
    except (IndexError, KeyError, OSError, TypeError, ValueError) as exc:
        raise ValueError(f"{message}. {exc}") from exc
