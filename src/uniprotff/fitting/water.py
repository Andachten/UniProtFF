"""CHARMM-style calibration targets from model-compound water interactions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .common import (
    COULOMB_KCAL_MOL_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
    index,
    number,
    sequence,
    values,
)

# CHARMM-modified TIP3P, ordered O, H, H. Rmin/2 values are in Å.
_TIP3P_CHARGES = [-0.834, 0.417, 0.417]
_TIP3P_SIGMA = 2 * np.array([1.7682, 0.2245, 0.2245]) / 2 ** (1 / 6)
_TIP3P_EPSILON = [0.1521, 0.046, 0.046]
_TIP3P_TYPES = ("OT", "HT", "HT")


def _water_parameters(value: Any, parameters: ArrayLike, label: str) -> np.ndarray:
    actual = values(value, (3,), label)
    if not np.allclose(actual, parameters, rtol=1.0e-5, atol=1.0e-8):
        raise ValueError(f"{label} differs from the native CHARMM-modified TIP3P model")
    return actual


def _lj(
    data: Mapping[str, Any],
    nonbonded: dict[int, dict],
    nbfix: dict[tuple[str, str], dict],
    distances: np.ndarray,
    radial_derivatives: np.ndarray | None,
) -> tuple[float, float | None]:
    molecule_size = len(distances)
    if "non_coulomb_kcal_mol" in data:
        energy = number(data["non_coulomb_kcal_mol"], "water non-Coulomb energy")
        derivative = None
        if radial_derivatives is not None:
            derivative = number(data.get("non_coulomb_derivative_kcal_mol_angstrom"), "water non-Coulomb derivative")
        return energy, derivative
    if len(nonbonded) != molecule_size:
        raise ValueError("water calibration needs reference Lennard-Jones terms for every solute atom or a supplied non-Coulomb baseline")
    water_sigma = _water_parameters(data.get("water_sigma_angstrom", _TIP3P_SIGMA), _TIP3P_SIGMA, "water sigma")
    water_epsilon = _water_parameters(data.get("water_epsilon_kcal_mol", _TIP3P_EPSILON), _TIP3P_EPSILON, "water epsilon")

    solute_sigma = np.array([nonbonded[i]["sigma_angstrom"] for i in range(molecule_size)])
    solute_epsilon = np.array([nonbonded[i]["epsilon_kcal_mol"] for i in range(molecule_size)])
    sigma = (solute_sigma[:, None] + water_sigma[None, :]) / 2
    epsilon = np.sqrt(solute_epsilon[:, None] * water_epsilon[None, :])
    for index, term in nonbonded.items():
        native_type = term["type"].upper()
        for water_index, water_type in enumerate(_TIP3P_TYPES):
            pair = tuple(sorted((native_type, water_type)))
            if pair in nbfix:
                sigma[index, water_index] = nbfix[pair]["sigma_angstrom"]
                epsilon[index, water_index] = nbfix[pair]["epsilon_kcal_mol"]
    ratio6 = (sigma / distances) ** 6
    energy = float(np.sum(4 * epsilon * (ratio6**2 - ratio6)))
    derivative = None
    if radial_derivatives is not None:
        derivative = float(np.sum(24 * epsilon * (ratio6 - 2 * ratio6**2) * radial_derivatives / distances))
    return energy, derivative


def water_rows(
    data: Mapping[str, Any],
    positions: np.ndarray,
    net_charge: float,
    nonbonded: dict[int, dict],
    nbfix: dict[tuple[str, str], dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Express water energy and optional distance-gradient targets as linear charge rows."""
    solute = values(data.get("positions_angstrom", positions), positions.shape, "water target solute geometry")
    water = values(data.get("water_positions_angstrom"), (3, 3), "water positions O,H,H").copy()
    charges = _water_parameters(data.get("water_charges_e", _TIP3P_CHARGES), _TIP3P_CHARGES, "water charges")
    energy_scale = number(data.get("energy_scale", 1.16 if net_charge == 0 else 1.0), "water energy scale")
    weight = number(data.get("weight", 1.0), "water weight")
    stationary_weight = number(data.get("stationary_weight", 0.0), "water stationary weight")
    if energy_scale <= 0 or weight <= 0 or stationary_weight < 0:
        raise ValueError("water energy scale and weight must be positive and stationary weight nonnegative")

    contact = data.get("contact_atoms")
    offset = number(
        data.get("distance_offset_angstrom", -0.2 if contact is not None and net_charge == 0 else 0.0),
        "water contact offset",
    )
    axis = None
    if contact is not None:
        pair = sequence(contact, "water contact_atoms")
        if len(pair) != 2:
            raise ValueError("water contact_atoms must contain one solute index and one water index")
        solute_index = index(pair[0], len(solute), "water contact solute index")
        water_index = index(pair[1], len(water), "water contact water index")
        axis = water[water_index] - solute[solute_index]
        distance = float(np.linalg.norm(axis))
        if distance + min(offset, 0) <= 0:
            raise ValueError("water contact offset crosses the solute contact atom")
        axis /= distance
        water += offset * axis
    elif offset != 0 or stationary_weight > 0:
        raise ValueError("water offset and stationary target require contact_atoms")

    displacements = water[None, :, :] - solute[:, None, :]
    distances = np.linalg.norm(displacements, axis=-1)
    if np.any(distances < 1.0e-6):
        raise ValueError("water and solute sites overlap")
    radial_derivatives = (displacements @ axis) / distances if stationary_weight > 0 else None
    lj_energy, lj_derivative = _lj(data, nonbonded, nbfix, distances, radial_derivatives)
    target = energy_scale * number(data.get("qm_interaction_energy_kcal_mol"), "water QM interaction energy")
    matrix = [COULOMB_KCAL_MOL_ANGSTROM * (1 / distances) @ charges]
    right = [target - lj_energy]
    weights = [weight]
    if radial_derivatives is not None:
        matrix.append(-COULOMB_KCAL_MOL_ANGSTROM * (radial_derivatives / distances**2) @ charges)
        right.append(-lj_derivative)
        weights.append(stationary_weight)
    return (
        np.asarray(matrix) / HARTREE_TO_KCAL_MOL,
        np.asarray(right) / HARTREE_TO_KCAL_MOL,
        np.asarray(weights),
        {
            "source": data.get("source", "supplied model-compound water interaction"),
            "water_model": "charmm-tip3p",
            "energy_scale": energy_scale,
            "distance_offset_angstrom": offset,
            "target_energy_kcal_mol": target,
            "non_coulomb_kcal_mol": lj_energy,
            "stationary_weight": stationary_weight,
        },
    )
