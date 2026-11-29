"""Train a conditional flow on masked regions of deposited protein backbones."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json
import os

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from uniprotff.gap_repair.flow import (
    ANGSTROM_SCALE, GapFlow, SequenceEncoder, bridge, condition, generate, pack,
)
from uniprotff.gap_repair.structures import Deposition
from uniprotff.storage import digest_file, read_json, write_json


@dataclass
class Chain:
    identity: str
    path: Path
    label: str
    sequence: str
    backbone: np.ndarray
    partners: np.ndarray
    embedding: np.ndarray | None = None


def collect(corpus):
    found = []
    seen = set()
    manifests = sorted(corpus.glob("manifest-*.json"))
    if not manifests:
        raise ValueError(f"no approved corpus manifests in {corpus}")
    @lru_cache(maxsize=8)
    def cached_structure(path):
        model = Deposition(path)
        return model, {label: model.backbone(label) for label in model.chains}

    for manifest in manifests:
        for item in json.loads(manifest.read_text())["entries"]:
            if item["file"] is None:
                continue
            key, entity = item["identifier"].split("_", 1)
            if key.upper() in {"1EMA", "1AKI", "1AAR"}:
                continue
            path = corpus / item["file"]
            model, chains = cached_structure(path)
            candidates = [label for label, slots in model.chains.items() if
                          any(slot and slot.entity == entity for slot in slots) and 35 <= len(slots) <= 400]
            if not candidates:
                continue
            label = max(candidates, key=lambda name: int(np.isfinite(chains[name][:, 1]).all(axis=1).sum()))
            seq = model.sequence(label)
            # Exclude close ubiquitin homologs used in the external interface masking benchmark.
            if seq in seen or "MQIFVKTLTGKTITLEVEPS" in seq or "VQRLIFAGKQLEDGRTL" in seq:
                continue
            backbone = chains[label]
            retained = np.isfinite(backbone[:, 1]).all(axis=1)
            if retained.sum() < 32:
                continue
            seen.add(seq)
            others = [points[:, 1] for name, points in chains.items() if name != label]
            partners = np.concatenate(others, axis=0) if others else np.empty((0, 3), np.float32)
            partners = partners[np.isfinite(partners).all(axis=1)]
            found.append(Chain(item["identifier"], path, label, seq, backbone, partners))
    return found


def split(cases, rng):
    groups = sorted({chain.identity.split("_", 1)[0] for chain in cases})
    if len(groups) < 6:
        raise ValueError("need at least six different PDB entries for separate training and held-out validation")
    rng.shuffle(groups)
    held = max(1, len(groups) // 8)
    buckets = {key: ("test" if i < held else "valid" if i < 2 * held else "train")
               for i, key in enumerate(groups)}
    return {name: [chain for chain in cases if buckets[chain.identity.split("_", 1)[0]] == name]
            for name in ("train", "valid", "test")}


def mask_positions(case, max_gap):
    usable = np.isfinite(case.backbone).all(axis=(1, 2)) & np.array([a != "X" for a in case.sequence])
    bonds = np.linalg.norm(case.backbone[1:, 0] - case.backbone[:-1, 2], axis=-1)
    connected = (bonds > 1.11) & (bonds < 1.66)
    points = {}
    for length in range(1, max_gap + 1):
        valid = []
        for start in range(1, len(usable) - length):
            stop = start + length
            if usable[start - 1:stop + 1].all() and connected[start - 1:stop].all():
                if np.linalg.norm(case.backbone[stop, 1] - case.backbone[start - 1, 1]) > 1.0:
                    valid.append((start, stop))
        if valid:
            points[length] = valid
    return points


def masks(cases, max_gap, rng, per_length):
    selected = []
    for case in cases:
        for ranges in mask_positions(case, max_gap).values():
            for i in rng.choice(len(ranges), min(len(ranges), per_length), replace=False):
                selected.append((case, *ranges[i]))
    if not selected:
        raise ValueError("no experimentally continuous backbone examples in this split")
    return selected


def teacher_samples(path, train, seed, max_gap):
    if path is None:
        return []
    data = read_json(path)
    if data["kind"] != "af2_pseudo_labels" or data["split_seed"] != seed:
        raise ValueError("AF2 teacher data and student split do not match")
    by_id = {(case.identity, case.label): case for case in train}
    samples, seen = [], set()
    for record in data["accepted"]:
        case = by_id.get((record["identifier"], record["label_asym_id"]))
        if case is None or record["source_sha256"] != digest_file(case.path):
            raise ValueError("AF2 pseudo-label must belong to this experimental training split")
        start, stop = record["start"], record["stop"]
        gaps, _ = Deposition(case.path).gaps(max_gap, case.label)
        if not any((g.chain, g.start, g.stop) == (case.label, start, stop) for g in gaps):
            raise ValueError("AF2 pseudo-label must span a currently unobserved internal segment")
        key = case.identity, case.label, start, stop
        target = np.asarray(record["target"], dtype=np.float32)
        if key in seen or not np.isfinite(target).all() or target.shape != (stop - start, 4, 3):
            raise ValueError("invalid or duplicated AF2 coordinates")
        seen.add(key)
        samples.append((case, start, stop, target, 0.30))
    if not samples:
        raise ValueError("no AF2 pseudo-labels passed the audit")
    return samples


def materialize(sample, max_gap):
    case, start, stop, *pseudo = sample
    target, weight = pseudo if pseudo else (case.backbone[start:stop], 1.0)
    frame, geom = condition(case.backbone, start, stop, case.partners)
    result = pack(geom, case.embedding[start:stop].astype(np.float32),
                  target=frame.encode(target).astype(np.float32), length=max_gap)
    result["example_weight"] = np.float32(weight)
    return result


def batches(samples, max_gap, device):
    records = [materialize(item, max_gap) for item in samples]
    return {key: torch.from_numpy(np.stack([record[key] for record in records])).to(device)
            for key in records[0]}


def velocity_loss(model, batch, generator):
    target = batch["target"]
    prior = bridge(batch, generator)
    t = torch.rand(len(target), generator=generator, device=target.device)
    expanded = t[:, None, None, None]
    location = prior * (1 - expanded) + target * expanded
    velocity = target - prior
    weights = batch["example_weight"][:, None, None, None]
    scale = 12 * (batch["mask"] * batch["example_weight"][:, None]).sum()
    delta = (model(location, t, batch) - velocity).square()
    return (delta * weights).sum() / scale, (velocity.square() * weights).sum() / scale


def evaluate(model, data, max_gap, generator, device, *, steps=16, samples=4):
    scores = defaultdict(list)
    with torch.inference_mode():
        for start in range(0, len(data), 12):
            items = data[start:start + 12]
            batch = batches(items, max_gap, device)
            expanded = {key: value.repeat_interleave(samples, dim=0) for key, value in batch.items()}
            predicted = generate(model, expanded, steps=steps, generator=generator)
            predicted = predicted.reshape(len(items), samples, *predicted.shape[1:]).cpu().numpy()
            baseline = batch["mean"].cpu().numpy()
            target = batch["target"].cpu().numpy()
            context = batch["context"].cpu().numpy()
            for i, (chain, lo, hi) in enumerate(items):
                length = hi - lo
                reference = target[i, :length, 1]
                error = np.linalg.norm(predicted[i, :, :length, 1] - reference, axis=-1)
                rmsd = np.sqrt(np.mean(error * error, axis=1)) * ANGSTROM_SCALE
                prior = np.sqrt(np.mean(np.sum((baseline[i, :length, 1] - reference)**2, axis=-1))) * ANGSTROM_SCALE
                bucket = f"{((length - 1) // 4) * 4 + 1}-{min(((length - 1) // 4 + 1) * 4, max_gap)}"
                record = [float(prior), float(np.median(rmsd)), float(rmsd.min())]
                scores["all"].append(record)
                scores[bucket].append(record)
                if np.any(context[i, :, 3] == 1):
                    scores["with_neighbor_chain_context"].append(record)
    return {key: {"masks": len(values), "linear_ca_rmsd_median_angstrom": float(np.median(values, axis=0)[0]),
                  "flow_sample_ca_rmsd_median_angstrom": float(np.median(values, axis=0)[1]),
                  "oracle_best_of_samples_ca_rmsd_median_angstrom": float(np.median(values, axis=0)[2])}
            for key, values in sorted(scores.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--encoder", type=Path, required=True)
    ap.add_argument("--encoder-family", choices=("esm2", "esmc"), default="esm2")
    ap.add_argument("-o", "--output-dir", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=4182)
    ap.add_argument("--max-gap", type=int, default=12)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--warm-start", type=Path, help="continue training from a compatible local flow directory")
    ap.add_argument("--teacher", type=Path, help="audited AlphaFold2 pseudo-labels for the training split")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if not (1 <= args.max_gap <= 24 and args.steps > 0 and args.batch > 0 and args.threads > 0
            and args.width >= 32 and args.width % 4 == 0 and args.layers > 0):
        raise ValueError("invalid training size or network configuration")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    random = torch.Generator(device=device).manual_seed(args.seed)
    cases = collect(args.corpus)
    splits = split(cases, rng)
    pseudo = teacher_samples(args.teacher, splits["train"], args.seed, args.max_gap)
    teacher_rng = np.random.default_rng(args.seed + 3)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    encoder = SequenceEncoder(args.encoder, device, args.encoder_family)
    print("Encoding", len(cases), "chains on", str(device), flush=True)
    ordered = sorted(cases, key=lambda case: len(case.sequence))
    for i in range(0, len(ordered), 12):
        group = ordered[i:i + 12]
        for chain, value in zip(group, encoder.encode([chain.sequence for chain in group]), strict=True):
            chain.embedding = value.astype(np.float16)
    dim = encoder.dimension
    del encoder

    training = masks(splits["train"], args.max_gap, rng, 8)
    validation = masks(splits["valid"], args.max_gap, rng, 1)
    testing = masks(splits["test"], args.max_gap, rng, 1)
    rng.shuffle(validation)
    rng.shuffle(testing)
    validation, testing = validation[:128], testing[:192]
    network = GapFlow(dim, args.width, args.layers).to(device)
    weights = args.encoder / "model.safetensors"
    warm_start_sha = None
    if args.warm_start:
        prior = read_json(args.warm_start / "model.json")
        for key, expected in {
            "encoder_family": args.encoder_family, "embedding_dim": dim, "width": args.width,
            "layers": args.layers, "max_gap": args.max_gap, "coordinate_scale_angstrom": ANGSTROM_SCALE,
            "encoder_weights_sha256": digest_file(weights),
        }.items():
            if prior[key] != expected:
                raise ValueError(f"warm-start checkpoint differs on {key}")
        warm_start_weights = args.warm_start / "flow.safetensors"
        warm_start_sha = digest_file(warm_start_weights)
        if warm_start_sha != prior["weight_sha256"]:
            raise ValueError("warm-start checksum mismatch")
        network.load_state_dict(load_file(warm_start_weights, device=str(device)))
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-4 if args.warm_start else 3e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=3e-5)
    baseline_batch = batches(validation[:min(len(validation), args.batch)], args.max_gap, device)
    learning_curve = []
    best_loss = float("inf")
    saved = None
    print("Splits", {name: len(selection) for name, selection in splits.items()},
          "training masks", len(training), flush=True)
    for step in range(1, args.steps + 1):
        network.train()
        selected = [training[j] for j in rng.integers(0, len(training), args.batch)]
        if pseudo:
            sampled = teacher_rng.choice(len(pseudo), min(len(pseudo), max(1, args.batch // 10)), replace=False)
            selected.extend(pseudo[j] for j in sampled)
        batch = batches(selected, args.max_gap, device)
        loss, _ = velocity_loss(network, batch, random)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 2)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 150 == 0 or step == args.steps:
            network.eval()
            with torch.inference_mode():
                verify_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
                val_loss, no_flow = velocity_loss(network, baseline_batch, verify_rng)
            row = {"step": step, "loss": float(loss.detach()), "valid_velocity_mse": float(val_loss),
                   "zero_velocity_mse": float(no_flow)}
            print(json.dumps(row), flush=True)
            learning_curve.append(row)
            if val_loss < best_loss:
                best_loss = float(val_loss)
                saved = {k: v.cpu().clone() for k, v in network.state_dict().items()}
    assert saved is not None
    network.load_state_dict(saved)
    network.eval()
    model_file = out / "flow.safetensors"
    temp = model_file.with_suffix(".tmp")
    save_file(saved, str(temp))
    temp.replace(model_file)
    try:
        encoder_location = os.path.relpath(args.encoder.resolve(), out)
    except ValueError:
        encoder_location = str(args.encoder.resolve())
    manifest = {
        "schema_version": 1, "encoder_family": args.encoder_family,
        "encoder_dir": encoder_location, "encoder_weights_sha256": digest_file(weights),
        "embedding_dim": dim, "width": args.width, "layers": args.layers, "max_gap": args.max_gap,
        "coordinate_scale_angstrom": ANGSTROM_SCALE, "seed": args.seed, "training_steps": args.steps,
        "weight_sha256": digest_file(model_file), "training_masks": len(training),
        "warm_start_sha256": warm_start_sha, "af2_teacher_masks": len(pseudo),
        "af2_teacher_data_sha256": digest_file(args.teacher) if args.teacher else None,
    }
    write_json(out / "model.json", manifest)
    evaluation_rng = torch.Generator(device=device).manual_seed(args.seed + 4)
    evaluation = evaluate(network, testing, args.max_gap, evaluation_rng, device)
    provenance = {
        "schema_version": 1, "model": manifest, "device": str(device), "learning_curve": learning_curve,
        "split": {kind: [
            {"identifier": case.identity, "chain": case.label, "source": str(case.path.resolve()),
             "source_sha256": digest_file(case.path), "residues": len(case.sequence),
             "neighbor_ca_positions": len(case.partners)} for case in records
        ] for kind, records in splits.items()},
        "test_sampling": {"samples_per_mask": 4, "integration_steps": 16, "superposition": False},
        "test_ca_rmsd": evaluation,
    }
    write_json(out / "training.json", provenance)
    print("Held-out results", json.dumps(evaluation), flush=True)


if __name__ == "__main__":
    main()
