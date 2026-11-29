"""Atomic project artifact storage with versioned JSON records."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock, Timeout


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifact_digests(root: Path, names: Iterable[str | Path]) -> dict[str, str]:
    """Hash named, nonempty files inside an artifact directory."""
    root = root.resolve()
    hashes = {}
    for name in dict.fromkeys(map(str, names)):
        relative = Path(name)
        path = (root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root):
            raise ValueError(f"artifact path is outside {root}: {name}")
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"missing or empty artifact: {path}")
        hashes[name] = digest_file(path)
    return hashes


def fingerprint(data: object) -> str:
    serialized = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def write_json(path: Path, value: dict[str, object]) -> None:
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path: Path, *, versioned: bool = True) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or (versioned and data.get("schema_version") != 1):
        raise ValueError(f"unsupported JSON object in {path}")
    return data


@contextmanager
def artifact_lock(path: Path, busy: Exception | None = None):
    """Hold an output lock, waiting only when the caller allows it."""
    lock = FileLock(str(path))
    try:
        acquired = lock.acquire(timeout=-1 if busy is None else 0)
    except Timeout as exc:
        if busy is None:
            raise
        raise busy from exc
    with acquired:
        yield
