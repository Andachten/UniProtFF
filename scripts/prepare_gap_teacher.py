"""Prepare and audit local AlphaFold2 pseudo-labels for training-only deposited gaps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gemmi
import numpy as np

from train_gap_flow import collect, split
from uniprotff.gap_repair.structures import AMINO, BACKBONE, Deposition
from uniprotff.storage import digest_file, read_json, write_json


def stage(corpus, folder, max_gap, seed, limit):
    folder.mkdir(parents=True, exist_ok=True)
    cases = split(collect(corpus), np.random.default_rng(seed))["train"]
    rng = np.random.default_rng(seed + 2)
    rng.shuffle(cases)
    metadata = []
    fasta = []
    for case in cases:
        if len(case.sequence) > 260 or "X" in case.sequence:
            continue
        source = Deposition(case.path)
        gaps, _ = source.gaps(max_gap, case.label)
        candidates = []
        for gap in gaps:
            if gap.chain != case.label:
                continue
            flanks = case.backbone[[gap.start - 1, gap.stop], 1]
            # This teacher is a monomer. Interface conditioning remains experimental.
            if len(case.partners) and np.min(np.linalg.norm(case.partners[:, None] - flanks, axis=-1)) < 9:
                continue
            candidates.append([gap.start, gap.stop])
        if candidates:
            name = f"teacher_{len(metadata):03}"
            metadata.append({"query": name, "identifier": case.identity, "label_asym_id": case.label,
                             "source_sha256": digest_file(case.path), "sequence": case.sequence,
                             "intervals": sorted(candidates)})
            fasta.append(f">{name}\n{case.sequence}\n")
        if len(metadata) == limit:
            break
    if not metadata:
        raise ValueError("no eligible training-only gaps for the local monomer teacher")
    index = {"schema_version": 1, "requests": metadata, "split_seed": seed, "max_gap": max_gap,
             "mode": "local AlphaFold2 monomer without templates"}
    write_json(folder / "requests.json", index)
    (folder / "queries.fasta").write_text("".join(fasta), encoding="ascii")
    print(len(metadata), "training-only AF2 queries", flush=True)


def predicted_backbone(model_path, expected_sequence):
    model = gemmi.read_structure(str(model_path))[0]
    chains = [chain for chain in model if len(chain)]
    if len(chains) != 1:
        raise ValueError("AF2 teacher output is not a monomer")
    residues = list(chains[0])
    if "".join(AMINO.get(residue.name, "X") for residue in residues) != expected_sequence:
        raise ValueError("AF2 teacher sequence does not match the deposited chain")
    coordinates = []
    for residue in residues:
        atoms = {atom.name: atom for atom in residue}
        coordinates.append([(atoms[name].pos.x, atoms[name].pos.y, atoms[name].pos.z) for name in BACKBONE])
    return np.array(coordinates)


def align_fragment(teacher, experimental, start, stop):
    window = np.r_[max(0, start - 3):start, stop:min(len(experimental), stop + 3)]
    window = window[np.isfinite(experimental[window]).all(axis=(1, 2))]
    source = teacher[window].reshape(-1, 3)
    target = experimental[window].reshape(-1, 3)
    shift = target.mean(axis=0)
    origin = source.mean(axis=0)
    u, _, vt = np.linalg.svd((source - origin).T @ (target - shift))
    correction = np.diag([1, 1, np.linalg.det(u @ vt)])
    aligned = (teacher - origin) @ (u @ correction @ vt) + shift
    anchor_errors = np.sqrt(np.mean(np.sum((aligned[[start - 1, stop]] - experimental[[start - 1, stop]])**2, axis=-1),
                                    axis=-1))
    local_rmsd = np.sqrt(np.mean(np.sum((aligned[window] - experimental[window])**2, axis=-1)))
    return aligned[start:stop], anchor_errors, local_rmsd


def audit(corpus, folder, predictions):
    index = read_json(folder / "requests.json")
    cases = split(collect(corpus), np.random.default_rng(index["split_seed"]))["train"]
    train = {(case.identity, case.label): case for case in cases}
    accepted, rejected = [], []
    for request in index["requests"]:
        case = train[(request["identifier"], request["label_asym_id"])]
        if request["source_sha256"] != digest_file(case.path) or request["sequence"] != case.sequence:
            raise ValueError("teacher request no longer matches its training deposition")
        query = request["query"]
        models = sorted(predictions.glob(f"{query}_unrelaxed_rank_001_*.pdb"))
        scores = sorted(predictions.glob(f"{query}_scores_rank_001_*.json"))
        intervals, _ = Deposition(case.path).gaps(index["max_gap"], case.label)
        current = {(g.start, g.stop) for g in intervals if g.chain == case.label}
        for start, stop in request["intervals"]:
            if (start, stop) not in current:
                raise ValueError("teacher interval must be a genuine internal absence in a training-only chain")
            row = {key: request[key] for key in ("identifier", "label_asym_id", "source_sha256")}
            row.update({"start": start, "stop": stop, "query": query})
            try:
                if len(models) != 1 or len(scores) != 1:
                    raise ValueError("missing or ambiguous ranked AF2 coordinates/confidence")
                coordinates = predicted_backbone(models[0], case.sequence)
                plddt = np.array(json.loads(scores[0].read_text())["plddt"], dtype=float)
                if plddt.shape != (len(case.sequence),) or not np.isfinite(plddt).all():
                    raise ValueError("invalid AF2 residue confidence mapping")
                if plddt[start - 1:stop + 1].min() < 80 or plddt[start:stop].mean() < 85:
                    raise ValueError("insufficient AF2 pLDDT at the gap or its flanks")
                target, anchor, local = align_fragment(coordinates, case.backbone, start, stop)
                if anchor.max() > 1.25 or local > 1.5:
                    raise ValueError("AF2 local prediction is inconsistent with fixed experimental flanks")
                cn = np.linalg.norm(np.concatenate((case.backbone[start - 1:start], target))[:, 2] -
                                    np.concatenate((target, case.backbone[stop:stop+1]))[:, 0], axis=-1)
                if not np.isfinite(target).all() or np.any((cn < 0.95) | (cn > 1.95)):
                    raise ValueError("AF2 pose fails peptide connectivity after experimental alignment")
            except (KeyError, ValueError, OSError) as error:
                rejected.append({**row, "reason": str(error)})
                continue
            accepted.append({**row, "target": target.tolist(), "plddt_min": float(plddt[start:stop].min()),
                             "plddt_mean": float(plddt[start:stop].mean()), "anchor_rmsd_angstrom": anchor.tolist(),
                             "local_fit_rmsd_angstrom": float(local),
                             "af2_structure_sha256": digest_file(models[0]),
                             "af2_confidence_sha256": digest_file(scores[0])})
    write_json(folder / "teacher.json", {"schema_version": 1, "kind": "af2_pseudo_labels",
                                        "requests_sha256": digest_file(folder / "requests.json"),
                                        "split_seed": index["split_seed"], "accepted": accepted,
                                        "rejected": rejected})
    print(len(accepted), "accepted AF2 labels;", len(rejected), "excluded", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--max-gap", type=int, default=12)
    parser.add_argument("--seed", type=int, default=4182)
    parser.add_argument("--limit", type=int, default=24)
    args = parser.parse_args()
    if args.predictions:
        audit(args.corpus, args.folder, args.predictions)
    else:
        stage(args.corpus, args.folder, args.max_gap, args.seed, args.limit)


if __name__ == "__main__":
    main()
