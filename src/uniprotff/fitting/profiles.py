"""Fit periodic torsion corrections against matched QM and MM surfaces."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any

import gemmi
import numpy as np
from scipy import linalg
from scipy.interpolate import CubicSpline

from .common import HARTREE_TO_KCAL_MOL, element_order, indices, number, positive_weights, sequence, values

_TORSION_METHOD = "weighted Fourier fit to conformer-centered QM − MM energies"
_CMAP_METHOD = "periodic CMAP fit to QM − MM energies"
NATIVE_CMAP_POINTS = 24
# Use the absolute cross-engine energy parity budget for interpolation loss.
_CMAP_TABULATION_TOLERANCE_KCAL_MOL = 0.02 / 4.184


def _periodicities(data: Mapping[str, Any]) -> tuple[int, ...]:
    terms = sequence(data.get("periodicities", [1, 2, 3]), "scan periodicities")
    if not terms or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in terms):
        raise ValueError("scan periodicities must be positive integers")
    if len(set(terms)) != len(terms):
        raise ValueError("scan periodicities must be distinct")
    return tuple(sorted(int(n) for n in terms))


def _check_torsion(
    item: Any,
    atom_count: int,
    bonds: set[tuple[int, int]],
    label: str,
) -> tuple[int, ...]:
    torsion = indices(item, 4, atom_count, label)
    if any(tuple(sorted(pair)) not in bonds for pair in zip(torsion, torsion[1:])):
        raise ValueError(f"{label} atoms must form a consecutive bonded path: {list(torsion)}")
    return torsion


def _center(data: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return data - np.average(data, axis=0, weights=weights)


def _correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    if np.std(first) < 1.0e-10 or np.std(second) < 1.0e-10:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def _frame_angles(
    scan: Mapping[str, Any],
    atoms: tuple[int, ...],
    declared: np.ndarray,
    atom_count: int,
) -> tuple[np.ndarray, dict]:
    if "geometries_angstrom" not in scan:
        return declared, {}
    coordinates = values(
        scan["geometries_angstrom"], (len(declared), atom_count, 3), "scan geometries_angstrom"
    )[:, atoms, :]
    bonds = np.diff(coordinates, axis=1)
    normals = np.cross(bonds[:, :2], bonds[:, 1:])
    if np.any(np.linalg.norm(normals, axis=-1) < 1.0e-8):
        raise ValueError(f"scan torsion {list(atoms)} has a collinear frame")
    measured = np.degrees([
        gemmi.calculate_dihedral(*(gemmi.Position(*point) for point in frame))
        for frame in coordinates
    ])
    discrepancy = float(np.max(np.abs((measured - declared + 180.0) % 360.0 - 180.0)))
    report = {"declared_angles_degrees": declared.tolist(), "max_angle_delta_degrees": discrepancy}
    if discrepancy > 0.5:
        report["warnings"] = ["Frame dihedrals differ from declared scan angles. Fitting uses the frame geometries."]
    return measured, report


def _scan_holdouts(designs: list[np.ndarray], targets: list[np.ndarray], profiles: list[tuple]) -> dict:
    if len(designs) < 2:
        return {"status": "requires_multiple_scans", "folds": []}
    folds, rank_deficient = [], []
    for index, (design, target, profile) in enumerate(zip(designs, targets, profiles)):
        training_design = np.vstack(designs[:index] + designs[index + 1:])
        training_target = np.concatenate(targets[:index] + targets[index + 1:])
        coefficients, _, rank, _ = linalg.lstsq(training_design, training_target, cond=1.0e-12)
        if rank != training_design.shape[1]:
            rank_deficient.append(index)
            continue
        folds.append({
            "scan": index,
            "source": profile[0].get("source", "supplied ORCA scan"),
            "rmse_kcal_mol": float(np.linalg.norm(target - design @ coefficients) / np.sqrt(profile[4].sum())),
        })
    return {
        "status": "partial" if rank_deficient else "evaluated",
        "folds": folds,
        "rank_deficient_folds": rank_deficient,
    }


def _fit_torsion_group(
    atoms: tuple[int, ...],
    group: list[dict],
    atom_count: int,
) -> tuple[dict, dict]:
    periodicities = _periodicities(group[0])
    design_blocks, residuals, profiles = [], [], []
    for scan in group:
        if _periodicities(scan) != periodicities:
            raise ValueError(f"all scans for torsion {list(atoms)} must specify the same periodicities")
        declared = values(scan.get("angles_degrees"), (None,), "scan angles_degrees")
        angles, geometry_report = _frame_angles(scan, atoms, declared, atom_count)
        size = len(angles)
        qm = values(scan.get("qm_energies_hartree"), (size,), "scan qm_energies_hartree")
        qm = (qm - qm[0]) * HARTREE_TO_KCAL_MOL
        mm = values(scan.get("mm_energies_kcal_mol"), (size,), "scan mm_energies_kcal_mol")
        mm = mm - mm[0]
        weights = positive_weights(scan, size, "scan", "point_weights")
        phase = np.radians(angles)[:, None] * np.asarray(periodicities)[None, :]
        design = np.column_stack((np.cos(phase), np.sin(phase)))
        design_blocks.append(_center(design, weights) * np.sqrt(weights)[:, None])
        residuals.append(_center(qm - mm, weights) * np.sqrt(weights))
        profiles.append((scan, angles, qm, mm, weights, design, geometry_report))

    matrix, target = np.vstack(design_blocks), np.concatenate(residuals)
    coefficients, _, rank, singular = linalg.lstsq(matrix, target, cond=1.0e-12)
    if rank != matrix.shape[1]:
        raise ValueError(f"torsion {list(atoms)} fit is rank deficient. Provide broader angular coverage or fewer periodicities")
    cosines, sines = np.split(coefficients, 2)
    amplitudes = np.hypot(cosines, sines)
    phases = np.degrees(np.arctan2(sines, cosines)) % 360.0
    term = {
        "atoms": list(atoms),
        "terms": [
            {
                "periodicity": periodicity,
                "amplitude_kcal_mol": float(amplitude),
                "phase_degrees": float(phase),
            }
            for periodicity, amplitude, phase in zip(periodicities, amplitudes, phases)
        ],
        "source": _TORSION_METHOD,
    }
    diagnostics = {
        "atoms": list(atoms),
        "rank": int(rank),
        "condition_number": float(singular[0] / singular[-1]),
        "profiles": [],
        "cross_validation": _scan_holdouts(design_blocks, residuals, profiles),
    }
    for scan, angles, qm, mm, weights, design, geometry_report in profiles:
        fitted = mm + design @ coefficients
        rmse_before = np.sqrt(np.average(_center(qm - mm, weights) ** 2, weights=weights))
        rmse_after = np.sqrt(np.average(_center(qm - fitted, weights) ** 2, weights=weights))
        fitted_frames = weights > 0
        diagnostics["profiles"].append({
            "source": scan.get("source", "supplied ORCA scan"),
            "baseline_source": scan.get("baseline_source", "supplied MM surface excluding the fitted torsion"),
            "angles_degrees": angles.tolist(),
            "qm_relative_kcal_mol": (qm - np.min(qm)).tolist(),
            "mm_baseline_relative_kcal_mol": (mm - np.min(mm)).tolist(),
            "mm_fitted_relative_kcal_mol": (fitted - np.min(fitted)).tolist(),
            "rmse_before_kcal_mol": float(rmse_before),
            "rmse_fitted_kcal_mol": float(rmse_after),
            "correlation_baseline": _correlation(qm[fitted_frames], mm[fitted_frames]),
            "correlation_fitted": _correlation(qm[fitted_frames], fitted[fitted_frames]),
            **geometry_report,
        })
    return term, diagnostics


def fit_torsions(
    scans: Sequence[dict],
    elements: tuple[str, ...],
    bonds: set[tuple[int, int]],
) -> tuple[list[dict], list[dict]]:
    groups: dict[tuple[int, ...], list[dict]] = defaultdict(list)
    for scan in scans:
        element_order(scan, elements, "scan")
        torsion = _check_torsion(scan.get("atoms"), len(elements), bonds, "scan torsion")
        groups[min(torsion, torsion[::-1])].append(scan)

    terms, diagnostics = [], []
    for atoms, group in sorted(groups.items()):
        term, report = _fit_torsion_group(atoms, group, len(elements))
        terms.append(term)
        diagnostics.append(report)
    return terms, diagnostics


def _periodic_axis(angles: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
    wrapped = np.round(angles % 360.0, 8) % 360.0
    unique = np.unique(wrapped)
    if len(unique) < 4:
        raise ValueError(f"CMAP {label} must cover at least four unique equally spaced angles")
    expected = np.arange(len(unique)) * (360.0 / len(unique))
    if not np.allclose(unique, expected, rtol=0.0, atol=1.0e-5):
        raise ValueError(f"CMAP {label} must cover a complete uniform circle including 0 degrees")
    return np.searchsorted(unique, wrapped), expected


def _sample_cmap(grid: np.ndarray, angles: np.ndarray) -> np.ndarray:
    axis = np.linspace(0, 360, len(grid) + 1)
    first = CubicSpline(axis, np.concatenate((grid, grid[:1])), axis=0, bc_type="periodic")(angles)
    return CubicSpline(
        axis, np.concatenate((first, first[:, :1]), axis=1), axis=1, bc_type="periodic",
    )(angles)


def native_cmap_table(grid: np.ndarray) -> tuple[np.ndarray, dict]:
    """Tabulate periodic bicubic CMAP on the common Amber/GROMACS 24-point axis."""
    size = len(grid)
    retained_knots = NATIVE_CMAP_POINTS % size == 0
    if size == NATIVE_CMAP_POINTS:
        table = grid
        maximum = rms = 0.0
    else:
        angles = np.linspace(0, 360, NATIVE_CMAP_POINTS, endpoint=False)
        table = _sample_cmap(grid, angles)
        # Sample both models at every source/runtime knot and midpoint. With nested knots
        # the runtime piecewise cubics can exactly represent the original periodic spline.
        audit = np.unique(np.concatenate((
            np.linspace(0, 360, 2 * size, endpoint=False),
            np.linspace(0, 360, 2 * NATIVE_CMAP_POINTS, endpoint=False),
        )))
        deviation = _sample_cmap(table, audit) - _sample_cmap(grid, audit)
        maximum = float(np.max(np.abs(deviation)))
        rms = float(np.sqrt(np.mean(deviation**2)))
    return table, {
        "source_points_per_axis": size,
        "runtime_points_per_axis": NATIVE_CMAP_POINTS,
        "retains_all_source_knots": retained_knots,
        "max_sampled_error_kcal_mol": maximum,
        "rms_sampled_error_kcal_mol": rms,
        "tolerance_kcal_mol": _CMAP_TABULATION_TOLERANCE_KCAL_MOL,
        "status": "accepted" if maximum <= _CMAP_TABULATION_TOLERANCE_KCAL_MOL else "out_of_tolerance",
    }


def fit_cmaps(
    surfaces: Sequence[dict],
    elements: tuple[str, ...],
    bonds: set[tuple[int, int]],
) -> tuple[list[dict], list[dict]]:
    maps, diagnostics = [], []
    seen = set()
    for surface in surfaces:
        element_order(surface, elements, "CMAP")
        torsions = sequence(surface.get("torsions"), "CMAP torsions")
        if len(torsions) != 2:
            raise ValueError("a CMAP surface needs two torsions")
        first, second = (
            _check_torsion(term, len(elements), bonds, "CMAP torsion")
            for term in torsions
        )
        key = tuple(sorted((min(first, first[::-1]), min(second, second[::-1]))))
        if key[0] == key[1] or key in seen:
            raise ValueError("CMAP terms must have distinct axes and a unique torsion pair")
        seen.add(key)

        phi = values(surface.get("phi_degrees"), (None,), "CMAP phi_degrees")
        psi = values(surface.get("psi_degrees"), (None,), "CMAP psi_degrees")
        phi_indices, phi_axis = _periodic_axis(phi, "phi axis")
        psi_indices, psi_axis = _periodic_axis(psi, "psi axis")
        size = len(phi_axis)
        if size != len(psi_axis) or not np.array_equal(phi_axis, psi_axis):
            raise ValueError("CMAP requires a square uniform periodic grid")
        shape = (len(phi), len(psi))
        qm = values(surface.get("qm_energies_hartree"), shape, "CMAP qm_energies_hartree")
        mm = values(surface.get("mm_energies_kcal_mol"), shape, "CMAP mm_energies_kcal_mol")
        residual = (qm - qm[0, 0]) * HARTREE_TO_KCAL_MOL - (mm - mm[0, 0])

        cells = tuple(np.meshgrid(phi_indices, psi_indices, indexing="ij"))
        grid = np.zeros((size, size))
        counts = np.zeros_like(grid)
        lowest = np.full_like(grid, np.inf)
        highest = np.full_like(grid, -np.inf)
        np.add.at(grid, cells, residual)
        np.add.at(counts, cells, 1)
        np.minimum.at(lowest, cells, residual)
        np.maximum.at(highest, cells, residual)
        deviation = float(np.max(highest - lowest))
        tolerance = number(surface.get("seam_tolerance_kcal_mol", 0.25), "CMAP seam tolerance")
        if tolerance < 0 or deviation > tolerance:
            raise ValueError(f"CMAP duplicate angles disagree by {deviation:.4g} kcal/mol across the periodic seam")
        grid /= counts
        grid -= np.mean(grid)
        correction_range = float(np.ptp(grid))
        if correction_range > 1000:
            raise ValueError(
                f"CMAP correction spans {correction_range:.5g} kcal/mol. "
                "Check the coordinate-to-atom map and physically admissible MM surface."
            )

        maps.append({
            "torsions": [list(first), list(second)],
            "angles_degrees": phi_axis.tolist(),
            "grid_kcal_mol": grid.tolist(),
            "source": _CMAP_METHOD,
        })
        diagnostics.append({
            "torsions": [list(first), list(second)],
            "grid_size": size,
            "native_tabulation": native_cmap_table(grid)[1],
            "observed_grid_cells": int(np.count_nonzero(counts)),
            "repeated_grid_cells": int(np.count_nonzero(counts > 1)),
            "max_angle_error_degrees": (surface.get("geometry_quality") or {}).get("max_angle_error_degrees"),
            "geometry_verification": "verified" if "geometry_quality" in surface else "energy_only",
            "baseline_sha256": surface.get("baseline_sha256"),
            "removed_native_cmap_terms": surface.get("removed_native_cmap_terms"),
            "qm_settings": surface.get("qm_settings"),
            "independent_validation_samples": 0,
            "sampled_qm_range_kcal_mol": float(np.ptp(qm) * HARTREE_TO_KCAL_MOL),
            "correction_range_kcal_mol": correction_range,
            "geometry_quality": surface.get("geometry_quality"),
            "grid_quality_report": surface.get("grid_quality_report"),
            "seam_deviation_kcal_mol": deviation,
            "source": surface.get("source", "supplied QM surface"),
            "baseline_source": surface.get("baseline_source", "supplied MM surface excluding this CMAP"),
        })
    return maps, diagnostics
