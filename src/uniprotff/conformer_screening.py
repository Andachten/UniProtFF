"""Screen chemically supported conformers with the TorchANI ANI-2x ensemble."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .workspace import project_root
from .storage import digest_file
from .structures import Atom, atomic_numbers


_ANI2X_ELEMENTS = frozenset(("H", "C", "N", "O", "F", "S", "Cl"))
_MODEL_REPO = "roitberg-group/ani2x"
_WEIGHT_NAME = "ani2x_state_dict.pt"
_PROJECT = project_root()


def ani2x_off_domain(cluster: dict) -> str | None:
    if cluster["charge"] != 0 or cluster["multiplicity"] != 1:
        return "ANI-2x is calibrated for neutral closed-shell chemistry"
    if any(atom["element"] not in _ANI2X_ELEMENTS for atom in cluster["atoms"]):
        return "the cluster contains an element outside the ANI-2x training set"
    if any(atom.get("formal_charge") or atom.get("radical_electrons") for atom in cluster["atoms"]):
        return "the cluster contains formal charges or radicals"
    if any(bond["kind"] != "covalent" for bond in cluster.get("bonds", ())):
        return "the cluster contains metal coordination or another noncovalent graph edge"
    return None


def score_ani2x(conformers: dict[str, list[Atom]]) -> dict:
    """Record ensemble energies and model evidence for the same chemical composition."""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HOME", str(_PROJECT / ".cache" / "huggingface"))
    os.environ.setdefault("TORCHANI_DATA_DIR", str(_PROJECT / ".cache" / "torchani"))
    os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1")
    from huggingface_hub import hf_hub_download
    import torch
    import torchani
    from torchani.paths import state_dicts_dir

    model_dir = state_dicts_dir()
    weights = model_dir / _WEIGHT_NAME
    if not weights.is_file():
        weights = Path(hf_hub_download(
            _MODEL_REPO, _WEIGHT_NAME, endpoint=os.environ["HF_ENDPOINT"],
            cache_dir=os.environ["HF_HOME"], local_dir=model_dir,
        ))
    model = torchani.models.ANI2x(device="cpu", dtype=torch.float64).eval()
    first = next(iter(conformers.values()))
    numbers = atomic_numbers(first)
    species = torch.tensor([numbers], dtype=torch.long)
    records = {}
    with torch.inference_mode():
        for name, atoms in conformers.items():
            if atomic_numbers(atoms) != numbers:
                raise ValueError("ANI-2x conformers require the same atom order and chemistry")
            coords = torch.tensor([[atom.position_angstrom for atom in atoms]], dtype=torch.float64)
            energy = model((species, coords), ensemble_values=True).energies[:, 0].numpy()
            if not np.isfinite(energy).all():
                raise RuntimeError(f"ANI-2x returned a nonfinite ensemble energy for conformer {name}")
            records[name] = {
                "energy_hartree": float(energy.mean()),
                "ensemble_stddev_hartree": float(energy.std(ddof=1)),
            }
    return {
        "status": "evaluated",
        "model": "TorchANI ANI-2x",
        "torchani_version": torchani.__version__,
        "torch_version": torch.__version__,
        "weights_source": f"https://huggingface.co/{_MODEL_REPO}",
        "weights_sha256": digest_file(weights),
        "conformers": records,
    }
