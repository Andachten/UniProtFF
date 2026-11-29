"""Regression tests for source indexing, units and force-field-specific fits."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from uniprotff.cluster_identity import cluster_binding
from uniprotff.fitting import OrcaHessian, fit_cluster, read_orca_hessian
from uniprotff.fitting.bonded import fit_bonded
from uniprotff.fitting.common import (
    BOHR_TO_ANGSTROM,
    COULOMB_KCAL_MOL_ANGSTROM,
    HARTREE_TO_KCAL_MOL,
)

from uniprotff.qm_identity import esp_identity

_REAL_HESSIAN = Path("runs/water-smoke/attempts/0001/job.hess")


def _cluster(elements, positions, pairs, **extra):
    return {
        "schema_version": 1,
        "charge": 0,
        "multiplicity": 1,
        "atoms": [
            {"element": element, "position_angstrom": list(position), "role": "core"}
            for element, position in zip(elements, positions)
        ],
        "bonds": [{"atoms": list(pair), "order": 1, "kind": "covalent"} for pair in pairs],
        **extra,
    }


def _esp(positions, charges, cluster):
    samples = np.random.default_rng(195).normal(size=(128, 3))
    grid = 5.5 * samples / np.linalg.norm(samples, axis=1, keepdims=True)
    potential = (1 / cdist(grid, np.asarray(positions) / BOHR_TO_ANGSTROM)) @ charges
    return {
        **esp_identity(
            [atom["element"] for atom in cluster["atoms"]], positions, cluster["charge"], cluster["multiplicity"],
        ),
        "cluster_binding": cluster_binding(cluster),
        "grid_bohr": grid.tolist(),
        "potential_au": potential.tolist(),
    }


class FittingTests(unittest.TestCase):
    @unittest.skipUnless(_REAL_HESSIAN.is_file(), "ORCA water smoke-test Hessian is available on F25")
    def test_real_orca_hessian(self):
        hessian = read_orca_hessian(_REAL_HESSIAN)
        self.assertEqual(hessian.elements, ("O", "H", "H"))
        self.assertEqual(hessian.matrix_hartree_bohr2.shape, (9, 9))
        cluster = _cluster(hessian.elements, hessian.positions_angstrom, [(0, 1), (0, 2)])
        patch = fit_cluster(cluster, hessian_path=_REAL_HESSIAN)
        self.assertEqual(len(patch["bonds"]), 2)
        self.assertEqual(len(patch["angles"]), 1)
        for bond in patch["bonds"]:
            self.assertTrue(0.95 < bond["length_angstrom"] < 1.03)
            self.assertTrue(1000.0 < bond["k_kcal_mol_angstrom2"] < 3000.0)
        self.assertTrue(95 < patch["angles"][0]["angle_degrees"] < 115)
        self.assertGreater(patch["angles"][0]["k_kcal_mol_rad2"], 0)
        json.dumps(patch, allow_nan=False)
        cluster["atoms"][0]["element"] = "N"
        with self.assertRaisesRegex(ValueError, "element order"):
            fit_cluster(cluster, hessian_path=_REAL_HESSIAN)

    def test_modified_seminario_shared_bond_angle_scaling(self):
        positions = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [-1, -1, 0]])
        pairs = [(0, 1), (1, 2), (1, 3)]
        elements = ("H", "C", "H", "H")
        cluster = _cluster(
            elements, positions, pairs, fit_targets={"bonds": [[0, 1]], "angles": [[0, 1, 2]]}
        )
        matrix = np.zeros((12, 12))
        derivatives = np.diag([4.0, 3.0, 1.0])
        for a, b in pairs:
            first, second = slice(a * 3, a * 3 + 3), slice(b * 3, b * 3 + 3)
            matrix[first, second] = matrix[second, first] = -derivatives
            matrix[first, first] += derivatives
            matrix[second, second] += derivatives
        hessian = OrcaHessian(elements, positions, matrix, ())
        bonds, angles, diagnostics = fit_bonded(cluster, hessian, elements)
        factor = HARTREE_TO_KCAL_MOL / BOHR_TO_ANGSTROM**2
        self.assertAlmostEqual(bonds[0]["k_kcal_mol_angstrom2"] / factor, 4.0)
        self.assertAlmostEqual(angles[0]["angle_degrees"], 90.0)
        self.assertAlmostEqual(angles[0]["k_kcal_mol_rad2"] / factor, 1 / (2 / 3 + 2 / 4))
        self.assertEqual(diagnostics["warnings"], [])

    def test_multiconformer_resp_respects_anchors_and_individual_caps(self):
        positions = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=float)
        target = np.array([-0.3, 0.3, 0.0, 0.09, -0.09])
        cluster = _cluster(
            ["O", "C", "H", "C", "H"],
            positions,
            [(0, 1), (0, 2), (0, 3), (3, 4)],
            fit_targets={"backbone_anchors": [0]},
        )
        for atom, cap in zip(cluster["atoms"][2:], ["left", "right", "right"]):
            atom.update(role="cap", cap_group=cap)
        second = positions.copy()
        second[4, 2] += 0.4
        profiles = [_esp(positions, target, cluster), _esp(second, target, cluster)]
        reference = {
            "forcefield": "ff19sb",
            "water_model": "opc",
            "anchor_charges_e": {"0": -0.3},
            "resp_restraint": {"strength": 0},
        }
        result = fit_cluster(cluster, esp_paths=profiles, reference=reference)
        q = [term["charge_e"] for term in result["charges"]]
        np.testing.assert_allclose(q, target, atol=1.0e-10)
        self.assertEqual(result["water_model"], "opc")
        self.assertAlmostEqual(q[3] + q[4], 0.0)
        self.assertEqual(result["diagnostics"]["electrostatics"]["conformers"], 2)
        with self.assertRaisesRegex(ValueError, "backbone anchor"):
            fit_cluster(cluster, esp_paths=profiles)
        with self.assertRaisesRegex(ValueError, "constraints are inconsistent"):
            fit_cluster(cluster, esp_paths=profiles, reference={
                **reference, "anchor_charges_e": {"0": -0.3, "3": 0.3, "4": 0.3},
            })

    def test_resp_restraint_shrinks_unconstrained_charge(self):
        geometry = [[0, 0, 0], [1, 0, 0]]
        cluster = _cluster(["C", "H"], geometry, [(0, 1)])
        target = _esp(geometry, np.array([-0.5, 0.5]), cluster)
        fitted = fit_cluster(cluster, esp_paths=[target])
        self.assertGreater(fitted["charges"][0]["charge_e"], -0.5)
        self.assertLess(fitted["charges"][0]["charge_e"], 0.0)
        self.assertAlmostEqual(sum(term["charge_e"] for term in fitted["charges"]), 0.0)

    def test_charmm_esp_requires_calibration_and_parent_water_model(self):
        geometry = [[0, 0, 0], [1, 0, 0]]
        cluster = _cluster(["C", "O"], geometry, [(0, 1)])
        target = _esp(geometry, np.array([0.3, -0.3]), cluster)
        with self.assertRaisesRegex(ValueError, "explicit ESP scale"):
            fit_cluster(cluster, esp_paths=[target], forcefield="charmm36m")
        reference = {"esp_scale": 1.1, "calibration_source": "synthetic calibrated target"}
        result = fit_cluster(cluster, esp_paths=[target], forcefield="charmm36m", reference=reference)
        self.assertAlmostEqual(result["charges"][0]["charge_e"], 0.33)
        self.assertEqual(result["water_model"], "charmm-tip3p")
        with self.assertRaisesRegex(ValueError, "expects water_model"):
            fit_cluster(
                cluster, esp_paths=[target], forcefield="charmm36m",
                reference={**reference, "water_model": "opc"},
            )

    def test_charmm_calibrates_water_energy_with_reference_lj(self):
        geometry = np.array([[0, 0, 0], [1.2, 0, 0]])
        water = np.array([[3.6, 0, 0], [2.65, 0, 0], [3.84, 0.93, 0]])
        shifted = water + [-0.2, 0, 0]
        target_charges = np.array([0.26, -0.26])
        cluster = _cluster(["C", "O"], geometry, [(0, 1)])
        distances = cdist(geometry, shifted)
        known_electrostatics = (
            COULOMB_KCAL_MOL_ANGSTROM * target_charges @ (1 / distances) @ [-0.834, 0.417, 0.417]
        )
        sigma = (np.array([[3.4], [3.05]]) + 2 * np.array([1.7682, 0.2245, 0.2245]) / 2 ** (1 / 6)) / 2
        epsilon = np.sqrt(np.array([[0.10], [0.13]]) * np.array([0.1521, 0.046, 0.046]))
        sigma[0, 0], epsilon[0, 0] = 3.45, 0.22
        ratio6 = (sigma / distances) ** 6
        lj = np.sum(4 * epsilon * (ratio6 * ratio6 - ratio6))
        reference = {
            "water_model": "charmm-tip3p",
            "source": "synthetic CHARMM-style reference",
            "nonbonded": [
                {"atom": 0, "type": "CT", "sigma_angstrom": 3.4, "epsilon_kcal_mol": 0.10,
                 "sigma_14_angstrom": 3.2, "epsilon_14_kcal_mol": 0.06},
                {"atom": 1, "type": "OT", "sigma_angstrom": 3.05, "epsilon_kcal_mol": 0.13},
            ],
            "nbfix": [{"types": ["CT", "OT"], "sigma_angstrom": 3.45, "epsilon_kcal_mol": 0.22}],
            "water_targets": [{
                "contact_atoms": [1, 0],
                "water_positions_angstrom": water.tolist(),
                "qm_interaction_energy_kcal_mol": float((known_electrostatics + lj) / 1.16),
            }],
        }
        patch = fit_cluster(cluster, forcefield="charmm36m", reference=reference)
        np.testing.assert_allclose([term["charge_e"] for term in patch["charges"]], target_charges)
        self.assertEqual(patch["nonbonded"][0]["epsilon_14_kcal_mol"], 0.06)
        calibration = patch["diagnostics"]["electrostatics"]["datasets"][0]
        self.assertAlmostEqual(calibration["non_coulomb_kcal_mol"], lj)
        self.assertAlmostEqual(calibration["energy_error_kcal_mol"], 0)
        self.assertEqual(calibration["water_model"], "charmm-tip3p")
        with self.assertRaisesRegex(ValueError, "declaring water_model"):
            fit_cluster(cluster, forcefield="charmm36m", reference={
                key: value for key, value in reference.items() if key != "water_model"
            })

    def test_torsion_fit_centers_qm_mm_offsets_by_conformer(self):
        atoms = ["C"] * 4
        cluster = _cluster(atoms, [[i, 0, 0] for i in range(4)], [(i, i + 1) for i in range(3)])
        angles = np.linspace(-180, 180, 13)
        phi = np.radians(angles)
        mm = 0.8 * np.cos(2 * phi + 0.2)
        correction = 2.20 * np.cos(phi - np.radians(37)) + 0.65 * np.cos(3 * phi)
        geometries = [
            [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, np.cos(angle), np.sin(angle)]]
            for angle in phi
        ]
        scans = []
        for i in range(2):
            scans.append({
                "atoms": list(range(4)) if i == 0 else list(range(3, -1, -1)),
                "angles_degrees": (angles + 360 if i == 0 else angles + 2).tolist(),
                "periodicities": [1, 3],
                "mm_energies_kcal_mol": (mm + 4 * i).tolist(),
                "qm_energies_hartree": ((mm + correction) / HARTREE_TO_KCAL_MOL - 50 * (i + 1)).tolist(),
                "geometries_angstrom": geometries,
            })
        patch = fit_cluster(cluster, scan_paths=scans)
        terms = patch["torsions"][0]["terms"]
        self.assertAlmostEqual(terms[0]["amplitude_kcal_mol"], 2.2)
        self.assertAlmostEqual(terms[0]["phase_degrees"], 37.0)
        self.assertAlmostEqual(terms[1]["amplitude_kcal_mol"], 0.65)
        profiles = patch["diagnostics"]["torsions"][0]["profiles"]
        self.assertLess(profiles[0]["max_angle_delta_degrees"], 1.0e-8)
        self.assertAlmostEqual(profiles[1]["max_angle_delta_degrees"], 2.0)
        self.assertLess(profiles[1]["rmse_fitted_kcal_mol"], 1.0e-8)
        self.assertTrue(profiles[1]["warnings"])
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            fit_cluster(cluster, scan_paths=[{
                "atoms": [0, 1, 2, 3], "angles_degrees": [0, 0], "mm_energies_kcal_mol": [1, 2],
                "qm_energies_hartree": [-30, -29],
            }])

    def test_cmap_periodic_seam_and_axis_orientation(self):
        cluster = _cluster(["C"] * 5, [[i, 0, 0] for i in range(5)], [(i, i + 1) for i in range(4)])
        phi = np.arange(-180, 181, 90)
        psi = phi[::-1]
        grid = np.sin(np.radians(phi))[:, None] + 2 * np.cos(np.radians(psi))[None, :]
        surface = {
            "torsions": [[0, 1, 2, 3], [1, 2, 3, 4]],
            "phi_degrees": phi.tolist(),
            "psi_degrees": psi.tolist(),
            "qm_energies_hartree": (grid / HARTREE_TO_KCAL_MOL - 120.0).tolist(),
            "mm_energies_kcal_mol": np.zeros_like(grid).tolist(),
            "max_angle_error_degrees": 0.0,
            "geometry_quality": {"status": "accepted"},
        }
        patch = fit_cluster(cluster, cmap_paths=[surface])
        diagnosis = patch["diagnostics"]["cmaps"][0]
        self.assertEqual(diagnosis["geometry_verification"], "energy_only")
        self.assertIsNone(diagnosis["max_angle_error_degrees"])
        result = patch["cmaps"][0]
        self.assertEqual(result["angles_degrees"], [0, 90, 180, 270])
        expected = np.array([0, 1, 0, -1])[:, None] + np.array([2, 0, -2, 0])
        np.testing.assert_allclose(result["grid_kcal_mol"], expected, atol=1.0e-8)
        surface["qm_energies_hartree"][-1][-1] += 1.0 / HARTREE_TO_KCAL_MOL
        with self.assertRaisesRegex(ValueError, "periodic seam"):
            fit_cluster(cluster, cmap_paths=[surface])


if __name__ == "__main__":
    unittest.main()
