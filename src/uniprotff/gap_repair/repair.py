"""Run fixed-context flow matching and append accepted internal protein gaps."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import gemmi
import numpy as np
from safetensors.torch import load_file
import torch

from ..model_assets import checkpoint_directory, encoder_directory, encoder_hashes
from ..preparation import _repair_atoms, _residue_id
from ..storage import digest_file, read_json, write_json
from ..structures import _read_model
from .flow import (
    ANGSTROM_SCALE, MAX_SEQUENCE, GapFlow, SequenceEncoder, checkpoint_paths, condition, generate, pack,
)
from .geometry import check_backbone, project_backbones, steric_check
from .relaxation import relax_fragment
from .stereochemistry import check_stereochemistry
from .structures import BACKBONE, Deposition


CHECKPOINT = checkpoint_directory("esm2")
ESMC_CHECKPOINT = checkpoint_directory("esmc")


def _load_flow(checkpoint, override_encoder, device):
    manifest_path, weights_path = checkpoint_paths(checkpoint)
    manifest = read_json(manifest_path)
    if manifest["coordinate_scale_angstrom"] != ANGSTROM_SCALE or manifest["encoder_family"] not in {"esm2", "esmc"}:
        raise ValueError("checkpoint has an incompatible coordinate scale or encoder family")
    if not 1 <= manifest["max_gap"] <= 24:
        raise ValueError("checkpoint has an invalid maximum gap length")
    if digest_file(weights_path) != manifest["weight_sha256"]:
        raise ValueError("velocity model checksum does not match the checkpoint manifest")
    encoder_path = encoder_directory(manifest_path, manifest, override_encoder)
    for filename, expected in encoder_hashes(manifest).items():
        file = encoder_path / filename
        if not file.is_file():
            raise ValueError(
                f"sequence encoder file missing: {file}. Run uniprotff models {manifest['encoder_family']} --download"
            )
        if digest_file(file) != expected:
            raise ValueError(f"sequence encoder checksum does not match the training manifest: {file}")
    encoder = SequenceEncoder(encoder_path, device, manifest["encoder_family"])
    if encoder.dimension != manifest["embedding_dim"]:
        raise ValueError("sequence encoder and flow checkpoint embedding widths differ")
    network = GapFlow(encoder.dimension, manifest["width"], manifest["layers"]).to(device)
    network.load_state_dict(load_file(weights_path, device=str(device)))
    return manifest, encoder, network.eval(), manifest_path


def _propose(encoder, network, backbone, partners, gap, sequence, samples, random):
    frame, geometry = condition(backbone, gap.start, gap.stop, partners)
    offset = max(0, min(len(sequence) - MAX_SEQUENCE, (gap.start + gap.stop - MAX_SEQUENCE) // 2))
    embedding, = encoder.encode([sequence[offset:offset + MAX_SEQUENCE]])
    packed = pack(geometry, embedding[gap.start - offset:gap.stop - offset])
    batch = {key: torch.from_numpy(value).to(encoder.device).unsqueeze(0).expand(samples, *value.shape)
             for key, value in packed.items()}
    result = generate(network, batch, steps=28, generator=random).cpu().numpy()
    return frame.decode(result)


def _sidechains(deposition, model_number, gap, backbone, tmp, seed, target, previous):
    # A temporary copy supplies PDBFixer with the experimental environment.
    # The persisted file is assembled separately from original mmCIF tokens.
    replacement = [[(name, name[0], value) for name, value in zip(BACKBONE, residue, strict=True)]
                   for residue in backbone]
    Deposition(deposition.source, model_number).append_gaps(tmp, [*previous, (gap, replacement)])
    structure, _ = _read_model(tmp, model_number)
    for index in reversed(range(len(structure))):
        if index != model_number - 1:
            del structure[index]
    keys = [(slot.author_chain, str(gemmi.SeqId(int(slot.number), slot.insertion or " ")), slot.name)
            for slot in gap.slots]
    allowed = set(keys)
    diagnostics = []
    _repair_atoms(structure, True, False, diagnostics, seed, allowed_residues=allowed)
    by_identity = {_residue_id(chain, residue): residue for chain in structure[0] for residue in chain
                   if _residue_id(chain, residue) in allowed}
    result = []
    for key, original in zip(keys, replacement, strict=True):
        residue = by_identity.get(key)
        if residue is None:
            raise RuntimeError(f"side-chain template could not locate new residue {key}")
        if any((row["chain"], row["residue"], row["resname"]) == key for row in diagnostics):
            raise RuntimeError(f"side-chain template refused generated residue {key}")
        added = [(atom.name, atom.element.name.upper(), np.array([atom.pos.x, atom.pos.y, atom.pos.z]))
                 for atom in residue if atom.name not in BACKBONE and not atom.element.is_hydrogen]
        if not added and target[len(result)] != "G":
            raise RuntimeError(f"side-chain template did not complete new residue {key}")
        result.append([*original, *added])
    return result


def _complete_candidates(deposition, model, gap, proposals, checks, anchors, environment, identities, tmp, seed,
                         target, chosen):
    left, right = anchors
    for candidate in sorted((item for item in checks if item["passed"]), key=lambda row: row["score"]):
        try:
            atoms = _sidechains(deposition, model, gap, proposals[candidate["sample"]], tmp, seed, target, chosen)
            atoms = relax_fragment(atoms, left, right, environment, identities, gap, seed + candidate["sample"])
        except (ValueError, RuntimeError) as error:
            candidate["sidechain_error"] = str(error)
            continue
        descriptors = [(i, name, element) for i, residue in enumerate(atoms) for name, element, _ in residue]
        points = np.array([point for residue in atoms for _, _, point in residue])
        candidate["completed_sterics"] = steric_check(points, descriptors, environment, identities, gap)
        candidate["completed_backbone"] = check_backbone(
            np.array([[atom[2] for atom in residue[:4]] for residue in atoms]), left, right,
        )
        candidate["stereochemistry"] = check_stereochemistry(atoms, gap.slots)
        if (candidate["completed_sterics"]["sterics_passed"] and candidate["completed_backbone"]["geometry_passed"]
                and candidate["stereochemistry"]["passed"]):
            entries = [(gap.chain, str(gap.slots[i].label), name, element) for i, name, element in descriptors]
            return atoms, candidate["sample"], points, entries
    return None


def repair_gaps(
    source: Path, output: Path, *, checkpoint: Path | None = None, encoder: Path | None = None,
    report: Path | None = None, model=1, chain=None, device="auto", samples=48, seed=4182,
    fallback_checkpoint: Path | None = None,
):
    """Generate only canonical, sequence-verified internal gaps in an experimental mmCIF."""
    checkpoint = checkpoint or checkpoint_directory('esm2')
    deposition = Deposition(source, model)
    output = Path(output).resolve()
    report = (Path(report) if report else output.with_suffix(".gap-repair.json")).resolve()
    if len({output, report, deposition.source}) != 3:
        raise ValueError("source, structure output and repair report must be distinct files")
    if output.suffix.lower() not in {".cif", ".mmcif", ".pdbx"}:
        raise ValueError("gap repair writes mmCIF to preserve deposited atom identifiers")
    if not 1 <= samples <= 64:
        raise ValueError("sample count must be between 1 and 64")
    if chain and chain not in deposition.chains and not any(
        slot is not None and slot.author_chain == chain for slots in deposition.chains.values() for slot in slots
    ):
        raise ValueError(f"chain {chain!r} is absent from the deposited protein sequence mapping")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    runtime = torch.device(device)
    manifest_path, _ = checkpoint_paths(checkpoint)
    manifest = read_json(manifest_path)
    gaps, skipped = deposition.gaps(manifest["max_gap"], chain)
    chosen = []
    if gaps:
        primary = _load_flow(checkpoint, encoder, runtime)
        manifest, _, _, manifest_path = primary
        random = torch.Generator(device=runtime).manual_seed(seed)
        fallback_random = torch.Generator(device=runtime).manual_seed(seed)
        fallback = None
        environment, identities = deposition.heavy_environment()
        environment = environment.reshape(-1, 3)
        backbones = {label: deposition.backbone(label) for label in deposition.chains}
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".gap-repair-", dir=output.parent) as staging:
            tmp = Path(staging) / "sidechains.cif"
            for gap in gaps:
                sequence = deposition.sequence(gap.chain)
                backbone = backbones[gap.chain]
                neighbors = [other[:, 1] for label, other in backbones.items() if label != gap.chain]
                partners = np.concatenate(neighbors) if neighbors else np.empty((0, 3))
                partners = partners[np.isfinite(partners).all(axis=1)]
                details = {**gap.report(), "residues": [slot.to_dict() for slot in gap.slots],
                           "neighbor_chain_ca_count": int(len(partners))}
                anchors = backbone[gap.start - 1], backbone[gap.stop]
                attempts = [(primary, random)]
                can_retry = fallback_checkpoint is not None and len(partners) and manifest["encoder_family"] == "esm2"
                for model_data, generator in attempts:
                    info, sequence_encoder, flow, location = model_data
                    samples_xyz = _propose(sequence_encoder, flow, backbone, partners, gap, sequence, samples, generator)
                    if not np.isfinite(samples_xyz).all():
                        raise RuntimeError("flow integration generated nonfinite coordinates")
                    proposals, checks = project_backbones(samples_xyz, *anchors, environment, identities, gap)
                    details["candidates"] = checks
                    selected = _complete_candidates(
                        deposition, model, gap, proposals, checks, anchors, environment, identities, tmp, seed,
                        sequence[gap.start:gap.stop], chosen,
                    )
                    details["encoder_family"] = info["encoder_family"]
                    details["checkpoint"] = str(location)
                    details["velocity_model_sha256"] = info["weight_sha256"]
                    if selected is not None:
                        atoms, sample, points, entries = selected
                        chosen.append((gap, atoms))
                        details["selected_sample"] = sample
                        details["status"] = "modeled"
                        environment = np.concatenate((environment, points))
                        identities.extend(entries)
                        break
                    if can_retry and model_data is primary:
                        try:
                            if fallback is None:
                                loaded = _load_flow(fallback_checkpoint, None, runtime)
                                if loaded[0]["encoder_family"] != "esmc":
                                    raise ValueError("the automatic secondary checkpoint must use ESM-C")
                                fallback = loaded
                        except (OSError, RuntimeError, ValueError) as error:
                            details["fallback_error"] = str(error)
                            continue
                        if gap.stop - gap.start <= fallback[0]["max_gap"]:
                            details["initial_attempt"] = {key: details[key] for key in (
                                "candidates", "encoder_family", "checkpoint", "velocity_model_sha256",
                            )}
                            attempts.append((fallback, fallback_random))
                else:
                    details["status"] = "no_physically_accepted_candidate"
                skipped.append(details)
    observation = deposition.append_gaps(output, chosen)
    unresolved = [row for row in skipped if row.get("status") != "modeled" and row.get("reason") != "terminus"]
    unobserved_chains = [row["label_asym_id"] for row in unresolved if row.get("reason") == "entire_chain_unobserved"]
    result = {
        "schema_version": 1, "source": str(deposition.source), "source_sha256": digest_file(deposition.source),
        "selected_model_number": model, "deposited_model_id": deposition.model,
        "checkpoint": str(manifest_path), "checkpoint_manifest_sha256": digest_file(manifest_path),
        "velocity_model_sha256": manifest["weight_sha256"], "encoder_family": manifest["encoder_family"],
        "method": "local conditional flow matching with fixed experimental flanks and context",
        "device": str(runtime), "samples_per_gap": samples, "seed": seed,
        "status": "needs_review" if unresolved else "repaired" if chosen else "no_internal_gap",
        **observation, "gaps": skipped, "modeled_gaps": len(chosen),
        "unresolved_internal_gaps": len(unresolved) - len(unobserved_chains), "unobserved_chains": unobserved_chains,
        "encoders_used": sorted({row["encoder_family"] for row in skipped if row.get("status") == "modeled"}),
        "passed": not unresolved, "report": str(report),
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    write_json(report, result)
    return result
