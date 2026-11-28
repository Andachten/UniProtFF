"""Shared units and input validation for parameter fitting."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
from scipy import constants

DocumentInput = Mapping[str, Any] | str | Path
HARTREE_TO_KCAL_MOL = (
    constants.physical_constants["Hartree energy"][0] * constants.Avogadro / (1000 * constants.calorie)
)
BOHR_TO_ANGSTROM = constants.physical_constants["Bohr radius"][0] / constants.angstrom
COULOMB_KCAL_MOL_ANGSTROM = HARTREE_TO_KCAL_MOL * BOHR_TO_ANGSTROM


def document(value: DocumentInput, label: str) -> dict[str, Any]:
    """Load an object while keeping the path as default provenance."""
    if isinstance(value, Mapping):
        return dict(value)
    path = Path(value)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    data.setdefault("source", str(path.resolve()))
    return data


def sequence(value: Any, label: str) -> Sequence:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be an array")
    return value


def values(value: Any, shape: tuple[int | None, ...], label: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain numeric values") from exc
    if array.ndim != len(shape) or any(
        size is not None and size != actual for size, actual in zip(shape, array.shape)
    ):
        raise ValueError(f"{label} must have shape {shape}, found {array.shape}")
    if not array.size or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must contain finite values")
    return array


def number(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if isinstance(value, bool) or not isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def index(value: Any, count: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < count:
        raise ValueError(f"{label} must be an atom index in [0, {count})")
    return int(value)


def indices(value: Any, size: int | None, count: int, label: str) -> tuple[int, ...]:
    result = tuple(index(item, count, label) for item in sequence(value, label))
    if (size is not None and len(result) != size) or not result or len(result) != len(set(result)):
        raise ValueError(f"{label} must contain {size or 'one or more'} distinct atom indices")
    return result


def index_key(value: Any, count: int, label: str) -> int:
    """Accept the decimal object keys used by JSON for indexed reference data."""
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    return index(value, count, label)


def element_order(data: Mapping[str, Any], expected: tuple[str, ...], label: str) -> None:
    elements = data.get("elements")
    if elements is not None:
        symbols = tuple(str(value).strip().capitalize() for value in sequence(elements, label))
        if symbols != expected:
            raise ValueError(f"{label} element order differs from the QM cluster")


def positive_weights(data: Mapping[str, Any], size: int, label: str, key: str) -> np.ndarray:
    weight = number(data.get("weight", 1.0), f"{label} weight")
    weights = values(data.get(key, np.ones(size)), (size,), f"{label} {key}")
    if weight <= 0 or np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError(f"{label} weights must be nonnegative with positive total weight")
    return weight * weights
