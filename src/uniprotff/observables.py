"""Compare independently estimated simulation observables with measurements."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import hypot

import numpy as np

from .fitting.common import number


def karplus_coupling_hz(
    angles_degrees: Sequence[float], *, a_hz: float, b_hz: float, c_hz: float, phase_degrees: float = 0.,
) -> np.ndarray:
    """Evaluate a source-matched Karplus relation on every trajectory sample."""
    angles = np.asarray(angles_degrees, dtype=float)
    coefficients = [number(value, "Karplus coefficient") for value in (a_hz, b_hz, c_hz)]
    phase = number(phase_degrees, "Karplus phase")
    if angles.ndim != 1 or not angles.size or not np.isfinite(angles).all():
        raise ValueError("Karplus evaluation needs a nonempty one-dimensional series of finite angles")
    cosine = np.cos(np.radians(angles + phase))
    a, b, c = coefficients
    return (a * cosine + b) * cosine + c


def assess_experimental_observables(records: Sequence[dict]) -> dict:
    """Score matched estimates in units of combined experimental and simulation standard error."""
    if not isinstance(records, Sequence) or isinstance(records, str):
        raise ValueError("validation_observables must be a list of matched observation records")
    scores, seen = [], set()
    for row in records:
        if not isinstance(row, Mapping):
            raise ValueError("an independent observation needs measured, native and candidate records")
        name = row.get("observable")
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError("independent observables must have distinct nonempty identities")
        seen.add(name)
        items = [row.get(field) for field in ("measurement", "native", "candidate")]
        if any(not isinstance(item, Mapping) for item in items):
            raise ValueError(f"{name}: provide measurement, native and candidate records")
        measurement, native, candidate = items
        units = measurement.get("unit")
        conditions = measurement.get("conditions")
        if (
            not isinstance(units, str) or not units.strip()
            or not isinstance(conditions, Mapping) or not conditions
            or any(item.get("unit") != units or item.get("conditions") != conditions for item in items)
        ):
            raise ValueError(f"{name}: experiment and simulations must share the observable, unit and conditions")
        values, errors = [], []
        for item in items:
            source = item.get("source")
            if not isinstance(source, str) or not source.strip():
                raise ValueError(f"{name}: each estimate needs its independent evidence source")
            values.append(number(item.get("value"), f"{name} estimate"))
            error = number(item.get("standard_error"), f"{name} standard error")
            if error <= 0:
                raise ValueError(f"{name}: standard errors must be positive")
            errors.append(error)
        measured, native_value, candidate_value = values
        experiment_error, native_error, candidate_error = errors
        native_z = (native_value - measured) / hypot(experiment_error, native_error)
        candidate_z = (candidate_value - measured) / hypot(experiment_error, candidate_error)
        scores.append({
            "observable": name, "unit": units, "conditions": dict(conditions), "measurement": dict(measurement),
            "native": {**native, "normalized_residual": native_z},
            "candidate": {**candidate, "normalized_residual": candidate_z},
            "candidate_outside_approximate_95_percent_when_native_agrees": abs(candidate_z) > 1.96 >= abs(native_z),
        })
    return {
        "status": "evaluated" if scores else "no_matched_experimental_observations",
        "observables": scores,
        "candidate_conflicts_with_experiment": any(
            row["candidate_outside_approximate_95_percent_when_native_agrees"] for row in scores
        ),
    }
