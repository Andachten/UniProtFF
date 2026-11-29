"""Constrained multi-conformer RESP and CHARMM electrostatics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg, optimize
from scipy.spatial.distance import cdist

from ..cluster_identity import cluster_binding
from ..qm_identity import esp_identity
from .common import (
    BOHR_TO_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    element_order,
    index,
    index_key,
    indices,
    number,
    positive_weights,
    sequence,
    values,
)
from .water import water_rows


@dataclass(frozen=True)
class ChargeData:
    matrix: np.ndarray
    target: np.ndarray
    weights: np.ndarray
    kind: str
    details: dict


def reference_nonbonded(reference: Mapping[str, Any], count: int) -> dict[int, dict]:
    """Retain typed force-field reference parameters in sigma/epsilon convention."""
    items = reference.get("nonbonded", [])
    if isinstance(items, Mapping):
        records = [
            {**entry, "atom": index_key(key, count, "reference nonbonded")}
            for key, entry in items.items() if isinstance(entry, Mapping)
        ]
        if len(records) != len(items):
            raise ValueError("reference nonbonded entries must be objects")
    else:
        records = sequence(items, "reference nonbonded")
    result = {}
    for entry in records:
        if not isinstance(entry, Mapping):
            raise ValueError("reference nonbonded entries must be objects")
        atom = index(entry.get("atom"), count, "reference nonbonded atom")
        atom_type = entry.get("type")
        if atom in result or not isinstance(atom_type, str) or not atom_type.strip():
            raise ValueError("reference nonbonded needs one named type per atom")
        term = {
            "atom": atom,
            "type": atom_type,
            "source": entry.get("source", reference.get("source", "supplied force-field reference")),
        }
        for suffix in ("", "_14"):
            sigma_key, epsilon_key = f"sigma{suffix}_angstrom", f"epsilon{suffix}_kcal_mol"
            if suffix and sigma_key not in entry and epsilon_key not in entry:
                continue
            sigma = number(entry.get(sigma_key), sigma_key)
            epsilon = number(entry.get(epsilon_key), epsilon_key)
            if sigma < 0 or epsilon < 0 or (sigma == 0 and epsilon > 0):
                raise ValueError(f"nonphysical Lennard-Jones reference on atom {atom}")
            term[sigma_key], term[epsilon_key] = sigma, epsilon
        if "charge_e" in entry:
            term["charge_e"] = number(entry["charge_e"], "reference nonbonded charge")
        for field in ("template_residue", "template_atom"):
            if field in entry:
                term[field] = entry[field]
        result[atom] = term
    return result


def reference_nbfix(reference: Mapping[str, Any]) -> dict[tuple[str, str], dict]:
    """Retain ordinary and 1–4 pair-specific CHARMM Lennard-Jones references."""
    result = {}
    for entry in sequence(reference.get("nbfix", []), "reference nbfix"):
        if not isinstance(entry, Mapping):
            raise ValueError("reference nbfix entries must be objects")
        names = sequence(entry.get("types"), "NBFIX types")
        if len(names) != 2 or any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("NBFIX requires a pair of named atom types")
        pair = tuple(sorted(name.strip().upper() for name in names))
        if pair in result:
            raise ValueError(f"duplicate NBFIX reference on {'/'.join(pair)}")
        term = {"types": list(pair), "source": entry.get("source", "supplied NBFIX reference")}
        for suffix in ("", "_14"):
            sigma_key, epsilon_key = f"sigma{suffix}_angstrom", f"epsilon{suffix}_kcal_mol"
            if suffix and sigma_key not in entry and epsilon_key not in entry:
                term[sigma_key], term[epsilon_key] = term["sigma_angstrom"], term["epsilon_kcal_mol"]
                continue
            sigma = number(entry.get(sigma_key), f"NBFIX {sigma_key}")
            epsilon = number(entry.get(epsilon_key), f"NBFIX {epsilon_key}")
            if sigma < 0 or epsilon < 0 or (sigma == 0 and epsilon > 0):
                raise ValueError(f"nonphysical NBFIX reference on {'/'.join(pair)}")
            term[sigma_key], term[epsilon_key] = sigma, epsilon
        result[pair] = term
    return result


def _cap_groups(
    atoms: Sequence[Mapping[str, Any]],
    neighbors: list[set[int]],
    reference: Mapping[str, Any],
) -> list[tuple[int, ...]]:
    cap_atoms = {i for i, atom in enumerate(atoms) if atom.get("role") == "cap"}
    if "cap_groups" in reference:
        groups = [
            indices(item, None, len(atoms), "reference cap group")
            for item in sequence(reference["cap_groups"], "reference cap_groups")
        ]
        listed = [atom for group in groups for atom in group]
        if set(listed) != cap_atoms or len(listed) != len(cap_atoms):
            raise ValueError("reference cap_groups must partition the cap atoms exactly")
        return groups
    explicit = defaultdict(list)
    for atom in sorted(cap_atoms):
        group = atoms[atom].get("cap_group")
        if group is not None:
            if not isinstance(group, (str, int)) or isinstance(group, bool) or group == "":
                raise ValueError("cap_group must be a nonempty name or integer")
            explicit[group].append(atom)
    if explicit:
        if sum(map(len, explicit.values())) != len(cap_atoms):
            raise ValueError("cap_group must be set on every cap atom when using named groups")
        return [tuple(group) for group in explicit.values()]

    groups = []
    remaining = set(cap_atoms)
    while remaining:
        start = min(remaining)
        component, stack = {start}, [start]
        remaining.remove(start)
        while stack:
            unseen = neighbors[stack.pop()] & remaining
            remaining -= unseen
            component.update(unseen)
            stack.extend(unseen)
        groups.append(tuple(sorted(component)))
    return groups


def _anchors(
    target_spec: Mapping[str, Any],
    reference: Mapping[str, Any],
    nonbonded: dict[int, dict],
    count: int,
) -> dict[int, float]:
    sources = reference.get("anchor_charges_e", {})
    if not isinstance(sources, Mapping):
        raise ValueError("reference anchor_charges_e must map atom indices to charges")
    anchors = {
        index_key(key, count, "anchor charge atom"): number(value, "anchor charge")
        for key, value in sources.items()
    }
    for item in sequence(target_spec.get("backbone_anchors", []), "fit_targets.backbone_anchors"):
        atom = index(item, count, "backbone anchor atom")
        if atom in anchors:
            continue
        if "charge_e" not in nonbonded.get(atom, {}):
            raise ValueError(f"backbone anchor {atom} needs a parent-force-field charge in reference.anchor_charges_e")
        anchors[atom] = nonbonded[atom]["charge_e"]
    return anchors


def _constraints(
    count: int,
    net_charge: float,
    caps: list[tuple[int, ...]],
    anchors: dict[int, float],
    reference: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    identity = np.eye(count)
    rows, targets = [np.ones(count)], [net_charge]
    for cap in caps:
        rows.append(np.sum(identity[list(cap)], axis=0))
        targets.append(0.0)
    for atom, charge in sorted(anchors.items()):
        rows.append(identity[atom])
        targets.append(charge)
    for group in sequence(reference.get("equivalence_groups", []), "reference equivalence_groups"):
        first, *equivalent = indices(group, None, count, "reference equivalence group")
        for atom in equivalent:
            rows.append(identity[first] - identity[atom])
            targets.append(0.0)
    for group in sequence(reference.get("charge_groups", []), "reference charge_groups"):
        if not isinstance(group, Mapping):
            raise ValueError("reference charge_groups must contain objects")
        group_atoms = indices(group.get("atoms"), None, count, "reference charge group")
        rows.append(np.sum(identity[list(group_atoms)], axis=0))
        targets.append(number(group.get("charge_e"), "charge group net charge"))
    return np.asarray(rows), np.asarray(targets)


def _esp_data(
    conformers: Sequence[dict],
    cluster: Mapping[str, Any],
    elements: tuple[str, ...],
    reference_positions: np.ndarray,
    scale: float,
) -> list[ChargeData]:
    datasets = []
    expected_binding = cluster_binding(cluster) if conformers else None
    for conformer in conformers:
        if conformer.get("elements") is None:
            raise ValueError(
                "ESP input needs ordered elements and electronic state. Use uniprotff qm or the original verified ORCA archive"
            )
        element_order(conformer, elements, "ESP conformer")
        charge, multiplicity = conformer.get("charge"), conformer.get("multiplicity")
        if type(charge) is not int or type(multiplicity) is not int or multiplicity < 1:
            raise ValueError("ESP input needs an integer charge and positive integer multiplicity")
        if charge != cluster.get("charge") or multiplicity != cluster.get("multiplicity"):
            raise ValueError("ESP charge or multiplicity differs from the QM cluster")
        positions = values(conformer.get("positions_angstrom"), (len(elements), 3), "ESP positions_angstrom")
        identity = esp_identity(elements, positions, charge, multiplicity)
        digest = conformer.get("conformer_sha256")
        binding = conformer.get("cluster_binding")
        if binding is not None and binding != expected_binding:
            raise ValueError("ESP ordered cluster binding differs from the QM cluster")
        if (digest is not None or binding is not None) and digest != identity["conformer_sha256"]:
            raise ValueError("ESP conformer checksum differs from its ordered geometry or electronic state")
        if binding is None and not np.allclose(positions, reference_positions, rtol=0, atol=2e-6):
            raise ValueError(
                "ESP without an ordered cluster binding must match its reference geometry. "
                "Use uniprotff qm for multiple or optimized conformers"
            )
        positions = positions / BOHR_TO_ANGSTROM
        grid = values(conformer.get("grid_bohr"), (None, 3), "ESP grid_bohr")
        potentials = values(conformer.get("potential_au"), (len(grid),), "ESP potential_au")
        distances = cdist(grid, positions)
        if np.any(distances < 1.0e-6):
            raise ValueError("ESP grid contains a point coincident with a solute atom")
        weights = positive_weights(conformer, len(grid), "ESP", "point_weights")
        datasets.append(ChargeData(1 / distances, scale * potentials, weights, "esp", {
            "source": conformer.get("source", "supplied ESP"),
            "identity": "ordered cluster" if binding is not None else "ordered reference geometry",
            "conformer_sha256": identity["conformer_sha256"],
            "identity_source": conformer.get("identity_source"),
            "charge": charge,
            "multiplicity": multiplicity,
            "points": len(grid),
            "scale": scale,
        }))
    return datasets


def _solve(
    datasets: list[ChargeData],
    constraints: np.ndarray,
    targets: np.ndarray,
    restrained: np.ndarray,
    strength: float,
    tightness: float,
) -> tuple[np.ndarray, int, float | None]:
    particular, _, _, _ = linalg.lstsq(constraints, targets, cond=1.0e-12)
    if np.max(np.abs(constraints @ particular - targets)) > 1.0e-8:
        raise ValueError("net-charge, cap, equivalence or frozen-anchor constraints are inconsistent")
    null = linalg.null_space(constraints, rcond=1.0e-12)
    if null.shape[1] == 0:
        return particular, 0, None

    weights = np.sqrt(np.concatenate([dataset.weights for dataset in datasets]))
    matrix = np.vstack([dataset.matrix for dataset in datasets]) * weights[:, None]
    observations = np.concatenate([dataset.target for dataset in datasets]) * weights
    design, residual = matrix @ null, observations - matrix @ particular
    coefficients, _, rank, singular = linalg.lstsq(design, residual, cond=1.0e-12)
    if rank != null.shape[1]:
        raise ValueError("charge fit is rank deficient in the unconstrained subspace. Add informative ESP or water targets, or equivalent/fixed charges")
    condition = float(singular[0] / singular[-1])
    if strength > 0 and np.any(restrained):
        q0 = particular[restrained]
        basis = null[restrained]
        factor = np.sqrt(2 * strength)

        def residuals(x: np.ndarray) -> np.ndarray:
            charges = q0 + basis @ x
            denominator = np.hypot(charges, tightness) + tightness
            return np.concatenate((design @ x - residual, factor * charges / np.sqrt(denominator)))

        def jacobian(x: np.ndarray) -> np.ndarray:
            charges = q0 + basis @ x
            radius = np.hypot(charges, tightness)
            denominator = radius + tightness
            derivative = factor / np.sqrt(denominator) * (1 - charges**2 / (2 * radius * denominator))
            return np.vstack((design, derivative[:, None] * basis))

        optimum = optimize.least_squares(
            residuals, coefficients, jac=jacobian, ftol=1.0e-12, xtol=1.0e-12, gtol=1.0e-12
        )
        if not optimum.success:
            raise RuntimeError(f"RESP fit did not converge: {optimum.message}")
        coefficients = optimum.x
    return particular + null @ coefficients, int(rank), condition


def _conformer_holdouts(
    datasets: list[ChargeData],
    conformer_count: int,
    rank: int,
    constraints: np.ndarray,
    targets: np.ndarray,
    restrained: np.ndarray,
    strength: float,
    tightness: float,
) -> dict:
    folds = []
    if rank == 0:
        return {"status": "parameters_fixed", "folds": folds}
    if conformer_count < 2:
        return {"status": "requires_multiple_conformers", "folds": folds}
    for index, dataset in enumerate(datasets[:conformer_count]):
        training = datasets[:index] + datasets[index + 1:]
        holdout = {"conformer": index, "source": dataset.details["source"]}
        try:
            charges, _, _ = _solve(training, constraints, targets, restrained, strength, tightness)
        except ValueError as exc:
            if "rank deficient" not in str(exc):
                raise
            holdout.update(status="rank_deficient")
        except RuntimeError as exc:
            holdout.update(status="refit_failed", reason=str(exc))
        else:
            residual = dataset.matrix @ charges - dataset.target
            holdout.update(status="evaluated", rmse_au=float(np.sqrt(np.average(residual**2, weights=dataset.weights))))
        folds.append(holdout)
    return {
        "status": "evaluated" if all(fold["status"] == "evaluated" for fold in folds) else "partial",
        "folds": folds,
    }


def fit_charges(
    cluster: Mapping[str, Any],
    atoms: Sequence[Mapping[str, Any]],
    positions: np.ndarray,
    neighbors: list[set[int]],
    conformers: Sequence[dict],
    forcefield: str,
    reference: Mapping[str, Any],
    nonbonded: dict[int, dict],
    nbfix: dict[tuple[str, str], dict],
) -> tuple[list[dict], dict]:
    count = len(atoms)
    elements = tuple(atom["element"].strip().capitalize() for atom in atoms)
    net_charge = number(cluster.get("charge"), "QM cluster charge")
    if not net_charge.is_integer():
        raise ValueError("QM cluster charge must be an integer")
    family_is_amber = forcefield == "amber19sb"
    water_targets = sequence(reference.get("water_targets", []), "reference water_targets")
    if family_is_amber and water_targets:
        raise ValueError("water-interaction charge calibration is available for the CHARMM36m strategy")
    scale = number(reference.get("esp_scale", 1.0), "ESP scale")
    calibration_source = reference.get("calibration_source")
    declared_calibration = isinstance(calibration_source, str) and bool(calibration_source.strip())
    if scale <= 0:
        raise ValueError("ESP scale must be positive")
    if family_is_amber and scale != 1:
        raise ValueError("Amber ff19SB RESP uses the original QM ESP")
    if not family_is_amber and conformers and (
        (not water_targets and ("esp_scale" not in reference or not declared_calibration))
        or (scale != 1 and not declared_calibration)
    ):
        raise ValueError("CHARMM36m needs water targets or an explicit ESP scale with calibration_source")
    datasets = _esp_data(conformers, cluster, elements, positions, scale)
    for target in water_targets:
        if not isinstance(target, Mapping):
            raise ValueError("reference water_targets must contain objects")
        element_order(target, elements, "water target")
        matrix, values_au, weights, details = water_rows(target, positions, net_charge, nonbonded, nbfix)
        datasets.append(ChargeData(matrix, values_au, weights, "water", details))

    caps = _cap_groups(atoms, neighbors, reference)
    anchors = _anchors(cluster.get("fit_targets", {}), reference, nonbonded, count)
    constraints, targets = _constraints(count, net_charge, caps, anchors, reference)
    config = reference.get("resp_restraint", {})
    if not isinstance(config, Mapping):
        raise ValueError("resp_restraint must be an object")
    strength = number(config.get("strength", 0.0005 if family_is_amber else 0.0), "RESP restraint strength")
    tightness = number(config.get("tightness_e", 0.1), "RESP restraint tightness")
    include_h = config.get("include_hydrogen", False)
    if strength < 0 or tightness <= 0 or not isinstance(include_h, bool):
        raise ValueError("RESP strength must be nonnegative, tightness positive, and include_hydrogen Boolean")
    restrained = np.array([element != "H" or include_h for element in elements], dtype=bool)
    charges, rank, condition = _solve(datasets, constraints, targets, restrained, strength, tightness)
    constraint_error = float(np.max(np.abs(constraints @ charges - targets)))
    if not np.all(np.isfinite(charges)) or constraint_error > 1.0e-8:
        raise RuntimeError("charge fit did not satisfy its hard charge constraints")

    method = "multi-conformer RESP" if family_is_amber else "CHARMM36m calibrated electrostatics"
    terms = [
        {"atom": i, "charge_e": float(charge), "source": "parent force-field anchor" if i in anchors else method}
        for i, charge in enumerate(charges)
    ]
    dataset_reports = []
    for dataset in datasets:
        residual = dataset.matrix @ charges - dataset.target
        report = {**dataset.details, "kind": dataset.kind}
        if dataset.kind == "esp":
            report["rmse_au"] = float(np.sqrt(np.average(residual**2, weights=dataset.weights)))
        else:
            report["energy_error_kcal_mol"] = float(residual[0] * HARTREE_TO_KCAL_MOL)
            if len(residual) > 1:
                report["stationary_error_kcal_mol_angstrom"] = float(residual[1] * HARTREE_TO_KCAL_MOL)
        dataset_reports.append(report)

    diagnostics = {
        "method": method,
        "calibration_source": calibration_source,
        "conformers": len(conformers),
        "free_parameter_rank": rank,
        "condition_number": condition,
        "net_charge_e": float(np.sum(charges)),
        "max_constraint_error_e": constraint_error,
        "cap_groups": [{"atoms": list(atoms), "charge_e": float(np.sum(charges[list(atoms)]))} for atoms in caps],
        "anchor_charges_e": {str(i): charge for i, charge in sorted(anchors.items())},
        "resp_restraint": {"strength": strength, "tightness_e": tightness, "include_hydrogen": include_h},
        "datasets": dataset_reports,
        "cross_validation": _conformer_holdouts(
            datasets, len(conformers), rank, constraints, targets, restrained, strength, tightness,
        ),
    }
    return terms, diagnostics
