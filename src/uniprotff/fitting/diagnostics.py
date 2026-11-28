"""Summarize the numerical and chemical evidence behind a parameter patch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def _coverage(requested: set, fitted: set) -> dict:
    return {
        "requested": len(requested),
        "fitted": len(requested & fitted),
        "missing": sorted(requested - fitted),
    }


def _path(atoms: Sequence[int]) -> tuple:
    path = tuple(atoms)
    return min(path, path[::-1])


def _axes(axes: Sequence[Sequence[int]]) -> tuple:
    return tuple(sorted(_path(axis) for axis in axes))


def fit_quality_report(cluster: Mapping, patch: Mapping) -> dict:
    """Report available fitting evidence separately from production acceptance."""
    evidence = patch["diagnostics"]
    targets = cluster.get("fit_targets", {})
    coverage = {
        family: _coverage(
            {_path(atoms) for atoms in targets[family]},
            {_path(term["atoms"]) for term in patch[family]},
        )
        for family in ("bonds", "angles", "torsions") if family in targets
    }
    if "cmap" in targets:
        coverage["cmaps"] = _coverage(
            {_axes((target["phi"], target["psi"])) for target in targets["cmap"]},
            {_axes(term["torsions"]) for term in patch["cmaps"]},
        )
    warnings = list(evidence.get("bonded", {}).get("warnings", ()))
    attempted = {
        "bonds": "bonded" in evidence,
        "angles": "bonded" in evidence,
        "torsions": "torsions" in evidence,
        "cmaps": "cmaps" in evidence,
    }
    for family, item in coverage.items():
        item["fitting_evidence_available"] = attempted[family]
    warnings += [
        f"{family}: {len(row['missing'])} requested terms have no fitted correction."
        for family, row in coverage.items() if row["missing"] and attempted[family]
    ]

    stationarity = evidence.get("hessian_stationarity", {})
    if stationarity and stationarity.get("status") != "minimum":
        warnings.append("A vibrationally verified Hessian minimum is unavailable.")
    charges = evidence.get("electrostatics", {})
    torsions = evidence.get("torsions", [])
    surfaces = evidence.get("cmaps", [])
    condition_numbers = [
        row["condition_number"] for row in [charges, *torsions]
        if row.get("condition_number") is not None
    ]
    if condition_numbers and max(condition_numbers) >= 1e6:
        warnings.append("At least one weighted design matrix has condition number ≥ 10⁶.")
    for torsion in torsions:
        for profile in torsion["profiles"]:
            warnings.extend(profile.get("warnings", ()))
    cross_validation = charges.get("cross_validation", {})
    if any(row["status"] == "rank_deficient" for row in cross_validation.get("folds", ())):
        warnings.append("An ESP holdout refit is rank deficient without the held-out conformer.")
    if any(torsion.get("cross_validation", {}).get("rank_deficient_folds") for torsion in torsions):
        warnings.append("A torsion holdout refit is rank deficient without the held-out conformer.")

    state = cluster.get("electronic_state", {})
    return {
        "schema_version": 1,
        "scope": "parameter-fitting evidence",
        "status": "completed_with_warnings" if warnings else "completed",
        "forcefield": patch["forcefield"],
        "water_model": patch["water_model"],
        "coverage": coverage,
        "hessian_stationarity": stationarity or None,
        "electronic_state": state or None,
        "charge_constraint_error_e": charges.get("max_constraint_error_e"),
        "electrostatics": {
            "fitted_charges": len(patch["charges"]),
            "free_parameter_rank": charges["free_parameter_rank"],
            "datasets": charges["datasets"],
            "cross_validation": cross_validation,
        } if charges else None,
        "torsion_profiles": [
            {
                "atoms": row["atoms"],
                "profiles": [
                    {
                        "source": profile["source"],
                        "samples": len(profile["angles_degrees"]),
                        "rmse_before_kcal_mol": profile["rmse_before_kcal_mol"],
                        "rmse_fitted_kcal_mol": profile["rmse_fitted_kcal_mol"],
                    }
                    for profile in row["profiles"]
                ],
            }
            for row in torsions
        ],
        "torsion_cross_validation": [
            {"atoms": row["atoms"], **row["cross_validation"]}
            for row in torsions if "cross_validation" in row
        ],
        "cmap_surface_evidence": surfaces,
        "max_condition_number": max(condition_numbers, default=None),
        "reference_parameter_count": len(patch["nonbonded"]),
        "warnings": list(dict.fromkeys(warnings)),
    }
