"""Public lookup of ncAA assembly templates and their local validation evidence."""

from __future__ import annotations

from pathlib import Path

from ._d_alanine import FF19SB_D_RESIDUE_ALIASES
from ._native_charmm_protein import native_charmm_residue_catalog
from ._native_protein import native_amber_residue_catalog
from ._ncaa_geometry import REPAIRABLE_NCAA
from .parameters import catalog_path, find_parameters
from .topology import normalize_forcefield

_WATER = {"amber19sb": "OPC", "charmm36m": "CHARMM-modified TIP3P"}
_DISPLAY = {"amber19sb": "ff19SB", "charmm36m": "CHARMM36m"}


def _amber_templates() -> dict[str, dict]:
    templates = native_amber_residue_catalog()
    templates.update({
        code: {
            "parent": parent,
            "native_residue": f"{parent} with D stereochemistry",
            "ccd_url": f"https://www.rcsb.org/ligand/{code}",
            "chemical_state": "Selected by the parent's protonation model",
            "cmap": "Reflected at internal D centers",
            "topology_sources": ["amber19/protein.ff19SB.xml"],
            "supported_placement": ["internal", "n_terminal", "c_terminal"],
        }
        for code, parent in FF19SB_D_RESIDUE_ALIASES.items()
    })
    return templates


def ncaa_catalog(code: str | None = None, family: str | None = None,
                 path: Path | None = None, *, verify: bool = False) -> dict:
    catalog = catalog_path(path)
    code = code.strip().upper() if code is not None else None
    family = normalize_forcefield(family) if family is not None else None
    templates = {
        "amber19sb": _amber_templates(),
        "charmm36m": native_charmm_residue_catalog(),
    }
    evidence = {}
    for entry in find_parameters(catalog, None, family):
        record = entry.record
        covered = record["scope"].get("ncaa_residues", ())
        if code is not None:
            covered = [residue for residue in covered if residue == code]
        if not covered or "production_ns" not in record:
            continue
        item = {"parameter_id": entry.id, "production_ns": record["production_ns"]}
        if verify:
            item["verified_files"] = entry.verify()
        for residue in covered:
            evidence.setdefault((entry.family, residue), []).append(item)
    rows = [
        {
            "ccd": residue, "forcefield": chosen, "water_model": _WATER[chosen], **template,
            "repair_heavy_atoms": residue in REPAIRABLE_NCAA,
            "evidence": evidence.get((chosen, residue), []),
        }
        for chosen, entries in templates.items() if family is None or family == chosen
        for residue, template in entries.items() if code is None or code == residue
    ]
    if not rows and code is not None:
        raise ValueError(f"no registered ncAA entry for {code}" + (f" with {_DISPLAY[family]}" if family else ""))
    return {"schema_version": 1, "catalog": str(catalog),
            "entries": sorted(rows, key=lambda entry: (entry["ccd"], entry["forcefield"]))}


def ncaa_text(result: dict, *, detail: bool) -> str:
    lines = []
    for row in result["entries"]:
        label = f"{row['ccd']:>3}  {_DISPLAY[row['forcefield']]} / {row['water_model']}"
        status = (f"{max(item['production_ns'] for item in row['evidence']):g} ns validation"
                  if row["evidence"] else "template available")
        repair = "  heavy-atom repair" if row["repair_heavy_atoms"] else ""
        lines.append(f"{label}  {row['native_residue']}  {status}{repair}")
        if detail:
            if row.get("charge_e") is not None:
                lines.append(f"  Internal residue charge {row['charge_e']:+g} e")
            if row.get("chemical_state"):
                lines.append(f"  {row['chemical_state']}")
            placement = row["supported_placement"]
            if isinstance(placement, list):
                placement = ", ".join(x.replace("_", " ") for x in placement)
            lines.append(f"  Placement  {placement}")
            for item in row["evidence"]:
                verified = f"  {item['verified_files']} files verified" if "verified_files" in item else ""
                lines.append(f"  uniprotff params {item['parameter_id']} --verify{verified}")
    return "\n".join(lines)
