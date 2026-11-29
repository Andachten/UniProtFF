"""Project-local gap model weights with pinned upstream encoder files."""

from __future__ import annotations

import os
from pathlib import Path

from .storage import artifact_lock, digest_file, read_json
from .workspace import project_root, resource_path


MODELS = {"esm2": "esm2-8m", "esmc": "esmc-300m"}


def shipped_checkpoint(family: str) -> Path:
    return resource_path(Path("models/gap-flow") / MODELS[family] / "model.json").parent


def checkpoint_directory(family: str) -> Path:
    shipped = shipped_checkpoint(family)
    trained = project_root() / ".local/gap-flow" / MODELS[family]
    if (trained / "model.json").is_file() and (trained / "flow.safetensors").is_file():
        return trained
    return shipped


def encoder_directory(manifest: Path, metadata: dict, override: Path | None = None) -> Path:
    if override is not None:
        return override.expanduser().resolve()
    family = metadata["encoder_family"]
    candidate = project_root() / "downloads/gap-flow" / MODELS[family]
    if manifest.parent.resolve() == shipped_checkpoint(family).resolve():
        return candidate
    path = (manifest.parent / Path(metadata["encoder_dir"]).expanduser()).resolve()
    if (path / "model.safetensors").is_file():
        return path
    return candidate if (candidate / "model.safetensors").is_file() else path


def encoder_hashes(metadata: dict) -> dict[str, str]:
    return metadata.get("encoder_source", {}).get(
        "files_sha256", {"model.safetensors": metadata["encoder_weights_sha256"]},
    )


def model_status(family: str, *, verify: bool = False) -> dict:
    checkpoint = checkpoint_directory(family)
    manifest = checkpoint / "model.json"
    result = {"family": family, "checkpoint": str(checkpoint), "verified": False}
    if not manifest.is_file():
        return {**result, "status": "missing_checkpoint", "missing": [str(manifest)], "changed": []}
    metadata = read_json(manifest)
    encoder = encoder_directory(manifest, metadata)
    expected = {checkpoint / "flow.safetensors": metadata["weight_sha256"]}
    expected.update({encoder / name: checksum for name, checksum in encoder_hashes(metadata).items()})
    missing = [str(p) for p in expected if not p.is_file()]
    changed = [str(p) for p, value in expected.items() if verify and p.is_file() and digest_file(p) != value]
    status = "changed" if changed else "missing_files" if missing else "ready"
    return {**result, "encoder": str(encoder), "status": status, "missing": missing,
            "changed": changed, "verified": verify and status == "ready"}


def download_encoder(family: str) -> dict:
    """Complete the exact encoder expected by the bundled velocity checkpoint."""
    manifest = shipped_checkpoint(family) / "model.json"
    metadata = read_json(manifest)
    source = metadata["encoder_source"]
    root = project_root()
    destination = root / "downloads/gap-flow" / MODELS[family]
    destination.mkdir(parents=True, exist_ok=True)
    cache = root / ".cache/huggingface"
    os.environ.setdefault("HF_HOME", str(cache))
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    with artifact_lock(destination / ".encoder.lock"):
        for name, expected in source["files_sha256"].items():
            target = destination / name
            if target.is_file() and digest_file(target) == expected:
                continue
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise ValueError("install the UniProtFF wheel with the [gap] extra first") from exc
            try:
                downloaded = Path(hf_hub_download(
                    source["repository"], name, revision=source["revision"], local_dir=destination,
                    cache_dir=cache / "hub", endpoint=os.environ["HF_ENDPOINT"], token=False,
                    etag_timeout=15, force_download=target.exists(),
                ))
            except Exception as exc:
                raise RuntimeError(
                    f"could not download {name} from {os.environ['HF_ENDPOINT']} for {family}. "
                    f"Retry the same command to reuse cached files. {exc}"
                ) from exc
            if digest_file(downloaded) != expected:
                raise ValueError(f"encoder SHA-256 mismatch after download: {downloaded}")
    return model_status(family, verify=True)
