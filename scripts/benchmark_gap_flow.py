"""Mask an experimental internal segment and compare a reconstruction in the deposited frame."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from uniprotff.gap_repair.structures import BACKBONE, Deposition
from uniprotff.storage import digest_file, read_json, write_json


def mask(source, output, chain, first, last):
    model = Deposition(source)
    bb = model.backbone(chain)
    if not 1 < first <= last < len(bb) or not np.isfinite(bb[first - 2:last + 1]).all():
        raise ValueError("a benchmark requires a fully observed segment and both flanks")
    endpoints, _ = model.link_endpoints()
    if any((chain, label) in endpoints for label in range(first, last + 1)):
        raise ValueError("benchmark may not mask a deposited covalent or coordination site")
    remove = {i for label in range(first, last + 1) for i, _ in model.groups[(chain, label)]}
    observed = [row for i, row in enumerate(model.original) if i not in remove]
    model.atom_loop.set_all_values([list(column) for column in zip(*observed, strict=True)])
    output.parent.mkdir(parents=True, exist_ok=True)
    model.document.write_file(str(output))
    masked = Deposition(output)
    if observed != masked.original:
        raise RuntimeError("experimental masking changed an atom outside the test segment")
    partners = [masked.backbone(label)[:, 1] for label in masked.chains if label != chain]
    partner_distance = None
    if partners:
        points = np.concatenate(partners)
        points = points[np.isfinite(points).all(axis=1)]
        if len(points):
            partner_distance = float(cdist(bb[first - 1:last, 1], points).min())
    write_json(output.with_suffix(".mask.json"), {
        "schema_version": 1, "experimental_source": str(source.resolve()), "source_sha256": digest_file(source),
        "masked_source": str(output.resolve()), "masked_sha256": digest_file(output), "label_asym_id": chain,
        "first_label_seq_id": first, "last_label_seq_id": last, "removed_atom_rows": len(remove),
        "original_atoms_outside_mask": len(observed), "nearest_partner_ca_angstrom": partner_distance,
    })


def _context(reference, chain, first, last, expected_ca):
    neighbors = [reference.backbone(label)[:, 1] for label in reference.chains if label != chain]
    partners = np.concatenate(neighbors) if neighbors else np.empty((0, 3))
    partners = partners[np.isfinite(partners).all(axis=1)]
    reference_contacts = cdist(expected_ca, partners) <= 8.0
    context = "interface" if reference_contacts.any() else "noninterface" if len(partners) else "single_chain"
    occupancies = [
        reference.occupancy(row)
        for label in (first - 1, last + 1)
        for _, row in reference.groups.get((chain, label), ())
        if reference.get(row, "label_atom_id") in BACKBONE and reference.occupancy(row) > 0
    ]
    anchor_minimum = min(occupancies)
    anchors = "fractional_occupancy" if anchor_minimum < 1.0 else "full_occupancy"
    return context, anchors, anchor_minimum, partners, reference_contacts


def _repair_evidence(repaired, repaired_hash, chain, first, last, report_path):
    path = report_path if report_path is not None else repaired.with_suffix(".gap-repair.json")
    if report_path is None and not path.is_file():
        return None
    report = read_json(path)
    if report.get("prepared_sha256") != repaired_hash:
        raise ValueError("the gap repair report describes a different reconstructed structure")
    interval = [row for row in report["gaps"] if (
        row["label_asym_id"], row["first_label_seq_id"], row["last_label_seq_id"]
    ) == (chain, first, last)]
    if len(interval) != 1:
        raise ValueError("the gap repair report does not identify the benchmark interval uniquely")
    row = interval[0]
    candidates = row.get("candidates", [])
    selected = next((candidate for candidate in candidates if candidate["sample"] == row.get("selected_sample")), {})
    return {
        "report_sha256": digest_file(path), "status": row.get("status", "unresolved"),
        "reason": row.get("reason"), "encoder": row.get("encoder_family", report["encoder_family"]),
        "candidate_count": len(candidates),
        "geometry_eligible_candidates": sum(item["passed"] for item in candidates),
        "selected_geometry_score": selected.get("score"),
    }


def _rmsd(first, second):
    return float(np.sqrt(((first - second)**2).sum(axis=-1).mean()))


def score(source, repaired, output, chain, first, last, report_path=None):
    reference, model = Deposition(source), Deposition(repaired)
    ref_backbone = reference.backbone(chain)
    if not 1 < first <= last < len(ref_backbone) or not np.isfinite(ref_backbone[first - 2:last + 1]).all():
        raise ValueError("a score requires a fully observed reference interval and both flanks")
    masked = {index for label in range(first, last + 1) for index, _ in reference.groups[(chain, label)]}
    expected = [row for index, row in enumerate(reference.original) if index not in masked]
    rep = {model.get(row, "id"): row for row in model.original}
    if any(rep.get(reference.get(row, "id")) != row for row in expected):
        raise ValueError("repaired structure changed an experimental atom outside the masked test interval")
    if any(rep.get(reference.get(reference.original[index], "id")) == reference.original[index]
           for index in masked):
        raise ValueError("the reconstructed interval still contains a masked reference atom")
    expected_xyz = ref_backbone[first - 1:last]
    modeled_xyz = model.backbone(chain)[first - 1:last]
    solved = bool(np.isfinite(modeled_xyz).all())
    length = last - first + 1
    length_group = ("1-4" if length <= 4 else "5-8" if length <= 8 else "9-12" if length <= 12 else "13+")
    left, right = ref_backbone[first - 2, 1], ref_backbone[last, 1]
    fraction = np.arange(1, length + 1)[:, None] / (length + 1)
    baseline = left + fraction * (right - left)
    context, anchors, anchor_minimum, partners, reference_contacts = _context(
        reference, chain, first, last, expected_xyz[:, 1],
    )
    contacts = None
    if solved and len(partners):
        recovered = cdist(modeled_xyz[:, 1], partners) <= 8.0
        matches = int(np.count_nonzero(recovered & reference_contacts))
        observed_count = int(reference_contacts.sum())
        recovered_count = int(recovered.sum())
        contacts = {
            "cutoff_angstrom": 8.0, "reference_count": observed_count,
            "modeled_count": recovered_count, "recovered_count": matches,
            "precision": matches / recovered_count if recovered_count else None,
            "recall": matches / observed_count if observed_count else None,
        }
    repaired_hash = digest_file(repaired)
    repair = _repair_evidence(repaired, repaired_hash, chain, first, last, report_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {
        "schema_version": 1, "original": str(source.resolve()), "repaired": str(repaired.resolve()),
        "original_sha256": digest_file(source), "repaired_sha256": repaired_hash,
        "label_asym_id": chain, "first_label_seq_id": first, "last_label_seq_id": last, "gap_length": length,
        "atom_rows_verified": len(expected), "max_experimental_displacement_angstrom": 0.0,
        "ca_rmsd_angstrom": _rmsd(expected_xyz[:, 1], modeled_xyz[:, 1]) if solved else None,
        "backbone_rmsd_angstrom": _rmsd(expected_xyz, modeled_xyz) if solved else None,
        "linear_ca_rmsd_angstrom": _rmsd(expected_xyz[:, 1], baseline),
        "status": "complete" if solved else "unresolved",
        "anchor_minimum_positive_occupancy": anchor_minimum, "partner_ca_contacts": contacts,
        "strata": {"length": length_group, "context": context, "anchors": anchors,
                   "encoder": repair["encoder"] if repair else "unspecified"},
        "repair_evidence": repair,
    })


def _coverage(records):
    solved = [item for item in records if item["status"] == "complete"]
    errors = [item["ca_rmsd_angstrom"] for item in solved]
    paired = [item["linear_ca_rmsd_angstrom"] for item in solved]
    agreement = [
        item["ca_rmsd_angstrom"] < item["linear_ca_rmsd_angstrom"] for item in solved
    ]
    return {
        "evaluated": len(records), "resolved": len(solved), "coverage": len(solved) / len(records),
        "ca_rmsd_median_angstrom": float(np.median(errors)) if errors else None,
        "ca_rmsd_p90_angstrom": float(np.percentile(errors, 90)) if errors else None,
        "linear_ca_rmsd_median_on_resolved_angstrom": float(np.median(paired)) if paired else None,
        "improved_over_linear": sum(agreement),
    }


def _production_evidence(records, index_path):
    index = read_json(index_path)
    scored_inputs = {(record["repaired_sha256"], record["original_sha256"]) for record in records
                     if record["status"] == "complete"}
    runs = {}
    for name, run in index["runs"].items():
        identity = run["gap_output_sha256"], run["experimental_stereochemistry_source_sha256"]
        if identity in scored_inputs:
            runs[name] = {
                "repaired_sha256": run["gap_output_sha256"], "forcefield": run["forcefield"],
                "water_model": run["water_model"], "last_time_ps": run["last_frame_ps"],
                "checkpoint_time_ps": run["checkpoint_time_ps"],
                "trajectory_qc_passed": run["trajectory_qc_passed"],
                "stereochemistry_passed": run["stereochemistry_passed"],
                "trajectory_sha256": run["trajectory_sha256"], "checkpoint_sha256": run["checkpoint_sha256"],
            }
    return {"index_sha256": digest_file(index_path), "matched_runs": runs}


def summarize(scores, output, production_index=None):
    reports = [read_json(path) for path in scores]
    if any("strata" not in record or "linear_ca_rmsd_angstrom" not in record for record in reports):
        raise ValueError("re-score earlier benchmark reports before summarizing them")
    identities = {
        tuple(record[key] for key in ("original_sha256", "repaired_sha256", "label_asym_id",
                                       "first_label_seq_id", "last_label_seq_id"))
        for record in reports
    }
    if len(identities) != len(reports):
        raise ValueError("the same benchmark reconstruction was supplied more than once")
    strata = {}
    for dimension in ("length", "context", "anchors", "encoder"):
        values = sorted({record["strata"][dimension] for record in reports})
        strata[dimension] = {
            value: _coverage([record for record in reports if record["strata"][dimension] == value])
            for value in values
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {
        "schema_version": 1, "benchmark": "masked_experimental_gaps",
        "aggregate": _coverage(reports), "strata": strata,
        "scores": [{"path": str(path.resolve()), "sha256": digest_file(path)} for path in scores],
        "production_evidence": _production_evidence(reports, production_index) if production_index else None,
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="mode", required=True)
    for name in ("mask", "score"):
        command = commands.add_parser(name)
        command.add_argument("source", type=Path)
        command.add_argument("-o", "--output", type=Path, required=True)
        command.add_argument("--chain", required=True)
        command.add_argument("--first", required=True, type=int)
        command.add_argument("--last", required=True, type=int)
        if name == "score":
            command.add_argument("--repaired", type=Path, required=True)
            command.add_argument("--repair-report", type=Path)
    summary = commands.add_parser("summarize")
    summary.add_argument("scores", nargs="+", type=Path)
    summary.add_argument("-o", "--output", type=Path, required=True)
    summary.add_argument("--production-index", type=Path, help="link prior checked MD by reconstructed and reference SHA-256")
    args = ap.parse_args()
    if args.mode == "mask":
        mask(args.source, args.output, args.chain, args.first, args.last)
    elif args.mode == "score":
        score(args.source, args.repaired, args.output, args.chain, args.first, args.last, args.repair_report)
    else:
        summarize(args.scores, args.output, args.production_index)


if __name__ == "__main__":
    main()
