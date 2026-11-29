"""Conditional flow matching for missing backbone atoms in a fixed local frame."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


ANGSTROM_SCALE = 4.0
CONTEXT_SIZE = 32
MAX_SEQUENCE = 1022


@dataclass(frozen=True)
class Frame:
    origin: np.ndarray
    basis: np.ndarray

    def encode(self, coordinates):
        return ((coordinates - self.origin) @ self.basis) / ANGSTROM_SCALE

    def decode(self, coordinates):
        return coordinates @ self.basis.T * ANGSTROM_SCALE + self.origin


def condition(backbone, start, stop, partner_ca):
    """Build inference-identical features while masking the whole experimental interval."""
    left, right = np.asarray(backbone[[start - 1, stop]], dtype=np.float64)
    origin = left[1]
    axis = right[1] - origin
    distance = np.linalg.norm(axis)
    if distance < 1.0:
        raise ValueError("flanking alpha carbons cannot define a stable local frame")
    axis /= distance
    orientation = [left[2] - origin, left[0] - origin, right[2] - right[1]]
    perpendicular = [v - np.dot(v, axis) * axis for v in orientation]
    cross = max(perpendicular, key=np.linalg.norm)
    norm = np.linalg.norm(cross)
    if norm < 0.3:
        raise ValueError("flanking atoms cannot determine a noncollinear local frame")
    cross /= norm
    frame = Frame(origin, np.column_stack([axis, cross, np.cross(axis, cross)]))
    anchors = frame.encode(np.stack([left, right]))
    count = stop - start
    fraction = np.arange(1, count + 1, dtype=np.float32) / (count + 1)
    mean = anchors[0] * (1 - fraction[:, None, None]) + anchors[1] * fraction[:, None, None]
    kept = np.isfinite(backbone[:, 1]).all(axis=1)
    kept[start:stop] = False
    indices = np.flatnonzero(kept)
    friends = np.asarray(partner_ca, dtype=np.float32).reshape(-1, 3)
    points = frame.encode(np.concatenate([backbone[kept, 1], friends], axis=0))
    is_partner = np.concatenate([np.zeros(len(indices)), np.ones(len(friends))])
    relative = np.concatenate([np.clip((indices - (start + stop - 1) / 2) / 18, -1, 1), np.zeros(len(friends))])
    separation = np.min(np.linalg.norm(points[:, None, :] - mean[None, :, 1, :], axis=-1), axis=1)
    selected = np.argsort(separation, kind="stable")[:CONTEXT_SIZE]
    context = np.zeros((CONTEXT_SIZE, 5), dtype=np.float32)
    context[:len(selected)] = np.column_stack([points, is_partner, relative])[selected]
    geometry = {
        "anchors": anchors.astype(np.float32),
        "mean": mean.astype(np.float32),
        "fraction": fraction,
        "context": context,
        "context_mask": np.arange(CONTEXT_SIZE) < len(selected),
    }
    return frame, geometry


class SequenceEncoder:
    """Read frozen residue embeddings from a project-local Transformers model."""

    def __init__(self, directory: Path, device, family="esm2"):
        try:
            from transformers import AutoConfig, AutoModel, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("gap repair requires the project gap extras") from error
        directory = Path(directory).expanduser().resolve(strict=True)
        self.device = torch.device(device)
        config = AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        model_type = config.model_type.replace("_", "").lower()
        if family == "esm2" and (model_type != "esm" or config.hidden_size != 320 or config.num_hidden_layers != 6):
            raise ValueError("the esm2 checkpoint requires the 6-layer, 320-channel ESM-2 8M encoder")
        if family == "esmc" and not model_type.startswith("esmc"):
            raise ValueError("the esmc checkpoint requires a compatible local ESM Cambrian encoder")
        self.family = family
        self.dimension = config.hidden_size
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        options = {"add_pooling_layer": False} if model_type == "esm" else {}
        self.model = AutoModel.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False, **options,
        ).eval().requires_grad_(False).to(self.device)

    @torch.inference_mode()
    def encode(self, sequences):
        if not sequences or any(not sequence or len(sequence) > MAX_SEQUENCE for sequence in sequences):
            raise ValueError("each encoder window must contain 1–1022 amino acids")
        values = self.tokenizer(
            list(sequences), return_tensors="pt", padding=True, return_special_tokens_mask=True,
        )
        mask = values.pop("special_tokens_mask").bool()
        keep = values["attention_mask"].bool() & ~mask
        if tuple(keep.sum(dim=1).tolist()) != tuple(map(len, sequences)):
            values = self.tokenizer(
                [" ".join(sequence) for sequence in sequences], padding=True,
                return_tensors="pt", return_special_tokens_mask=True,
            )
            mask = values.pop("special_tokens_mask").bool()
            keep = values["attention_mask"].bool() & ~mask
        if tuple(keep.sum(dim=1).tolist()) != tuple(map(len, sequences)):
            raise ValueError("encoder tokenization did not preserve one token per sequence residue")
        model_input = {key: value.to(self.device) for key, value in values.items()
                       if key in {"input_ids", "attention_mask"}}
        result = self.model(**model_input).last_hidden_state.to(torch.float32).cpu()
        return [features[selected].numpy() for features, selected in zip(result, keep, strict=True)]


class GapFlow(nn.Module):
    """A small velocity field with residue and fixed-geometry attention."""

    def __init__(self, embedding_dim, width=96, layers=3):
        super().__init__()
        self.sequence = nn.Sequential(nn.LayerNorm(embedding_dim), nn.Linear(embedding_dim, width))
        self.state = nn.Linear(12 + 12 + 24 + 2 + 9, width)
        self.context = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width))
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, width * 3, batch_first=True, dropout=0.0,
                                       activation="gelu", norm_first=True),
            layers, enable_nested_tensor=False,
        )
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 12))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.register_buffer("frequencies", torch.tensor([1, 2, 4, 8]), persistent=False)

    def forward(self, coordinates, time, batch):
        b, n = coordinates.shape[:2]
        phases = time[:, None] * self.frequencies * (2 * torch.pi)
        timing = torch.cat([time[:, None], phases.sin(), phases.cos()], dim=-1)
        size = batch["mask"].sum(dim=1).to(coordinates.dtype) / 12
        features = torch.cat([
            coordinates.flatten(2), batch["mean"].flatten(2),
            batch["anchors"].reshape(b, 1, 24).expand(-1, n, -1),
            batch["fraction"].unsqueeze(-1),
            size[:, None, None].expand(-1, n, 1),
            timing[:, None].expand(-1, n, -1),
        ], dim=-1)
        residue = self.state(features) + self.sequence(batch["embedding"])
        context = self.context(batch["context"])
        received = self.cross(residue, context, context, key_padding_mask=~batch["context_mask"],
                              need_weights=False)[0]
        residue = self.blocks(self.norm(residue + received), src_key_padding_mask=~batch["mask"])
        return self.out(residue).reshape_as(coordinates) * batch["mask"][..., None, None]


def bridge(batch, generator):
    """A random bridge ending at both fixed flanks, with independent atomic noise."""
    mean = batch["mean"]
    shape = (*mean.shape[:2], 3)
    b, n, _ = shape
    steps = torch.randn((b, n + 1, 3), dtype=mean.dtype, device=mean.device, generator=generator)
    cumulative = steps.cumsum(dim=1)
    endpoint = cumulative[torch.arange(b, device=mean.device), batch["mask"].sum(dim=1)][:, None]
    translation = cumulative[:, :n] - batch["fraction"][..., None] * endpoint
    noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
    return (mean + .34 * translation.unsqueeze(-2) + .16 * noise) * batch["mask"][..., None, None]


def pack(geometry, embeddings, *, target=None, length=None):
    n = len(embeddings)
    size = length or n
    if not 0 < n <= size:
        raise ValueError("gap length does not fit the requested batch")
    result = dict(geometry)
    for key, data in (("mean", geometry["mean"]), ("fraction", geometry["fraction"]), ("embedding", embeddings)):
        result[key] = np.pad(data, [(0, size - n)] + [(0, 0)] * (data.ndim - 1))
    result["mask"] = np.arange(size) < n
    if target is not None:
        result["target"] = np.pad(target, [(0, size - n), (0, 0), (0, 0)])
    return result


@torch.inference_mode()
def generate(model, batch, *, steps, generator):
    if steps < 2:
        raise ValueError("flow integration needs at least two steps")
    positions = bridge(batch, generator)
    time = torch.zeros(positions.shape[0], device=positions.device, dtype=positions.dtype)
    dt = 1 / steps
    for i in range(steps):
        current = time + i * dt
        first = model(positions, current, batch)
        second = model(positions + dt * first, current + dt, batch)
        positions = positions + 0.5 * dt * (first + second)
    return positions


def checkpoint_paths(directory):
    directory = Path(directory).resolve(strict=True)
    return directory / "model.json", directory / "flow.safetensors"
