"""Report experimental PDB occurrence and parameter and production evidence by element."""

from __future__ import annotations

from pathlib import Path

import gemmi

from .parameters import catalog_path, read_catalog
from .storage import digest_file, read_json


def _verify_coordinate_cache(project: Path, rows: list[dict]) -> int:
    verified = 0
    for row in rows:
        if not row["observed_examples"]:
            continue
        evidence = row.get("coordinate_evidence", {})
        if "path" not in evidence:
            raise ValueError(f"{row['symbol']}: the inventory has no local coordinate evidence path")
        file = (project / evidence["path"]).resolve(strict=True)
        if not file.is_relative_to(project) or digest_file(file) != evidence["sha256"]:
            raise ValueError(f"{row['symbol']}: the coordinate evidence failed SHA-256 verification")
        model = gemmi.read_structure(str(file))[0]
        observed = {
            residue.name for chain in model for residue in chain
            if any(atom.element.atomic_number == row["atomic_number"] and atom.occ > 0 for atom in residue)
        }
        if observed != set(evidence["residues"]):
            raise ValueError(f"{row['symbol']}: the cached coordinates disagree with the reported residues")
        verified += 1
    return verified


def element_coverage(symbol: str | None, inventory_path: Path | None, catalog: Path | None,
                     *, verify: bool = False) -> dict:
    catalog = catalog_path(catalog)
    inventory_path = inventory_path or catalog.with_name("pdb-elements.json")
    snapshot = read_json(inventory_path)
    entries = read_catalog(catalog)
    validation_path = inventory_path.with_name("element-validation.json")
    validation = read_json(validation_path)["elements"] if validation_path.is_file() else {}
    native_path = catalog.with_name("native-ion-audit.json")
    native = read_json(native_path)["elements"] if native_path.is_file() else {}
    rows = []
    for row in snapshot["elements"]:
        element = row["symbol"]
        parameters = [
            {"id": entry.id, "forcefield": entry.family, "revision": entry.record["revision"],
             "relativity": entry.record.get("relativity")}
            for entry in entries if element in entry.record.get("elements", ())
        ]
        rows.append({
            **row, "parameters": parameters, "production": validation.get(element, []),
            "native_monatomic": native.get(element, []),
        })
    summary = {
        "periodic_table": len(rows),
        "released_ccd": sum(row["ccd_component_count"] > 0 for row in rows),
        "deposited_coordinates_confirmed": sum(bool(row["observed_examples"]) for row in rows),
        "parameter_catalog": sum(bool(row["parameters"]) for row in rows),
        "production_10ns": sum(bool(row["production"]) for row in rows),
        "native_monatomic_templates_passed": sum(
            template["passed"] for row in rows for template in row["native_monatomic"]
        ),
        "pdb_elements_with_native_monatomic": sum(
            bool(row["observed_examples"]) and any(record["passed"] for record in row["native_monatomic"])
            for row in rows
        ),
    }
    if symbol:
        atomic_number = gemmi.Element(symbol).atomic_number
        if not atomic_number:
            raise ValueError(f"unknown chemical element {symbol!r}")
        rows = [row for row in rows if row["atomic_number"] == atomic_number]
    if verify:
        project = catalog.parent.parent
        ccd = snapshot["ccd"]
        path = (project / ccd["path"]).resolve(strict=True)
        if not path.is_relative_to(project) or digest_file(path) != ccd["sha256"]:
            raise ValueError("the cached CCD SHA-256 differs from the element inventory")
        summary["verified_coordinate_examples"] = _verify_coordinate_cache(project, rows)
    return {
        "schema_version": 1, "inventory": str(inventory_path.resolve()),
        "summary": summary, "ccd": snapshot["ccd"], "isotopes": snapshot["isotopes"], "elements": rows,
    }


def coverage_text(result: dict, *, detail: bool) -> str:
    summary = result["summary"]
    lines = [
        f"{summary['deposited_coordinates_confirmed']}/{summary['periodic_table']} elements with confirmed PDB coordinates",
        f"{summary['parameter_catalog']} in the local catalog, {summary['production_10ns']} present in verified 10 ns systems",
    ]
    if summary["native_monatomic_templates_passed"]:
        lines.append(
            f"{summary['native_monatomic_templates_passed']} monatomic templates passed an ion–water single-point check "
            f"covering {summary['pdb_elements_with_native_monatomic']} elements observed in PDB"
        )
    if "verified_coordinate_examples" in summary:
        lines.append(f"{summary['verified_coordinate_examples']} coordinate examples and the CCD digest verified")
    for row in result["elements"]:
        if not detail and not row["ccd_component_count"]:
            continue
        observed = ", ".join(list(row["observed_examples"])[:6]) or "—"
        cases = ", ".join(sorted({case["id"] for case in row["production"]})) or "—"
        lines.append(f"{row['symbol']:>2}  {row['atomic_number']:>3}   PDB {observed}   10 ns {cases}")
        if detail:
            for entry in row["parameters"]:
                relativity = f", {entry['relativity']}" if entry["relativity"] else ""
                lines.append(f"    parameters  {entry['id']} / {entry['forcefield']} r{entry['revision']}{relativity}")
            for record in row["native_monatomic"]:
                if record["passed"]:
                    lines.append(f"    monatomic   {record['template']} / {record['forcefield']}  {record['charge_e']:+g} e")
    return "\n".join(lines)
