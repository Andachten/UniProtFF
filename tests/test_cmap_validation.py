"""Regression tests for preregistered CMAP validation and model selection."""

from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from uniprotff.cluster_identity import cluster_binding
from uniprotff.cmap_validation import (
    _holdout_plan, _qm_level, _training_sha256, _verified_holdout, assess_cmap_patch,
)
from uniprotff.fitting.common import HARTREE_TO_KCAL_MOL
from uniprotff.observables import assess_experimental_observables, karplus_coupling_hz


def _input():
    cluster = {
        "atoms": [{"element": "C", "position_angstrom": [float(i), 0., 0.]} for i in range(5)],
        "bonds": [{"atoms": [i, i + 1], "order": 1} for i in range(4)],
        "charge": 0, "multiplicity": 1,
    }
    return cluster, {
        "torsions": [[0, 1, 2, 3], [1, 2, 3, 4]],
        "phi_degrees": [0., 90., 180., 270.], "psi_degrees": [0., 90., 180., 270.],
        "qm_settings": {"method": "HF", "basis": "STO-3G", "charge": 0, "multiplicity": 1},
        "qm_energies_hartree": np.arange(16).reshape(4, 4).tolist(),
        "geometries_angstrom": [[atom["position_angstrom"] for atom in cluster["atoms"]]] * 16,
    }


class CmapValidationTests(TestCase):
    def test_validation_plan_has_two_off_grid_cuts_without_training_overlap(self):
        _, training = _input()
        plan = _holdout_plan(training)
        self.assertEqual(len(plan), 7)
        for axis in ("phi", "psi"):
            self.assertEqual(sum(axis in point["cuts"] for point in plan), 4)
            self.assertTrue(all(point[f"{axis}_degrees"] % 90 == 45 for point in plan))

    def test_swapped_reference_or_angle_does_not_repurpose_holdout(self):
        cluster, training = _input()
        plan = _holdout_plan(training)
        points = [{**row, "status": "unresolved"} for row in plan]
        holdout = {
            "schema_version": 1,
            "training_sha256": _training_sha256(cluster, training),
            "cluster_binding": cluster_binding(cluster),
            "qm_level": _qm_level(training["qm_settings"]),
            "points": points, "planned_points": plan,
        }
        accepted, planned = _verified_holdout(cluster, training, holdout, Path("."))
        self.assertEqual((accepted, planned), ([], 7))
        different_level = {**training, "qm_settings": {**training["qm_settings"], "method": "B3LYP"}}
        with self.assertRaisesRegex(ValueError, "differ from their training surface"):
            _verified_holdout(cluster, different_level, holdout, Path("."))
        points[0]["phi_degrees"] = 0.0
        with self.assertRaisesRegex(ValueError, "preregistered off-grid angle"):
            _verified_holdout(cluster, training, holdout, Path("."))

    def test_choose_candidate_only_with_complete_improvements_at_identical_frames(self):
        cluster, training = _input()
        reference_energy = np.arange(7, dtype=float)
        points = [{**point, "geometries_angstrom": [[0., 0., 0.]], "orca_version": "6.1.1",
                   "qm_energy_hartree": float(energy / HARTREE_TO_KCAL_MOL)}
                  for point, energy in zip(_holdout_plan(training), reference_energy, strict=True)]
        holdout = {"training_sha256": "training", "qm_level": _qm_level(training["qm_settings"])}
        model = {
            "forcefield": "amber19sb", "provenance": {"water_model": "OPC"},
            "cluster_atoms": {}, "topology": SimpleNamespace(atoms=lambda: []),
        }
        parent, candidate = SimpleNamespace(**model), SimpleNamespace(**model)
        with patch("uniprotff.cmap_validation._verified_holdout", return_value=(points, 7)), \
                patch("uniprotff.cmap_validation._scan_frames", return_value="the same atom order"), \
                patch("uniprotff.cmap_validation.evaluate_mm_surface",
                      side_effect=[reference_energy * 1.8 + 25, reference_energy + 100]) as evaluator:
            result = assess_cmap_patch(parent, candidate, cluster, training, holdout, artifact_root=Path("."))
        self.assertEqual(result["decision"], "adopt_candidate")
        self.assertTrue(all(result["criteria"].values()))
        self.assertAlmostEqual(result["candidate"]["relative_energy_rmse_kcal_mol"], 0)
        self.assertIs(evaluator.call_args_list[0].args[1], evaluator.call_args_list[1].args[1])

        with patch("uniprotff.cmap_validation._verified_holdout", return_value=(points[:3], 7)):
            result = assess_cmap_patch(parent, candidate, cluster, training, holdout, artifact_root=Path("."))
        self.assertEqual(result["decision"], "retain_parent")
        self.assertEqual(result["status"], "insufficient_evidence")


class ExperimentalValidationTests(TestCase):
    def test_karplus_relation_and_independent_matched_uncertainty(self):
        np.testing.assert_allclose(karplus_coupling_hz([0., 90., 180.], a_hz=5, b_hz=1, c_hz=2), [8., 2., 6.])
        evidence = {"unit": "Hz", "conditions": {"temperature_kelvin": 298, "termini": "matched synthetic"},
                    "source": "independent synthetic observation", "standard_error": 0.2}
        row = {
            "observable": "NCalpha proton coupling",
            "measurement": {**evidence, "value": 6.0},
            "native": {**evidence, "value": 5.9},
            "candidate": {**evidence, "value": 8.0},
        }
        result = assess_experimental_observables([row])
        self.assertTrue(result["candidate_conflicts_with_experiment"])
        self.assertEqual(result["status"], "evaluated")
        self.assertAlmostEqual(result["observables"][0]["candidate"]["normalized_residual"], 2. / np.sqrt(0.08))
        row["candidate"]["conditions"] = {"temperature_kelvin": 340}
        with self.assertRaisesRegex(ValueError, "share the observable, unit and conditions"):
            assess_experimental_observables([row])
        self.assertEqual(assess_experimental_observables([])["status"], "no_matched_experimental_observations")
