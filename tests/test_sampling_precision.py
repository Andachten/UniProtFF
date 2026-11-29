"""Regression cases for physical sampling reports and independent repeats."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.signal import lfilter

from uniprotff.sampling_geometry import _regular_schedule
from uniprotff.sampling_precision import combine_sampling_replicates, statistical_inefficiency, summarize_series
from uniprotff.storage import digest_file, write_json


class SamplingPrecisionTests(unittest.TestCase):
    def test_correlated_ar1_frames_are_not_independent(self):
        noise = np.random.default_rng(2026).normal(size=100_100)
        values = lfilter([1], [1, -0.9], noise)[100:]
        self.assertAlmostEqual(statistical_inefficiency(values), 19, delta=4)
        report = summarize_series(values, 10, 0.1, occupancy=False)
        self.assertLess(report["effective_samples"], len(values) / 14)
        self.assertGreater(report["integrated_autocorrelation_ps"], 70)
        self.assertLess(report["confidence_interval_95"][0], 0)
        self.assertGreater(report["confidence_interval_95"][1], 0)

    def test_constant_series_does_not_get_a_zero_width_confidence_interval(self):
        report = summarize_series(np.full(1000, 6), 10, 0.5, occupancy=False)
        self.assertEqual(report["status"], "no_observed_variation")
        self.assertEqual(report["mean"], 6)
        self.assertIsNone(report["confidence_interval_95"])

    def test_irregular_schedule_only_discards_a_short_terminal_interval(self):
        self.assertEqual(_regular_schedule(np.array([0., 10., 20., 22.])), (10., True))
        self.assertEqual(_regular_schedule(np.array([0., 10., 12., 30.])), (None, False))
        self.assertEqual(_regular_schedule(np.array([0., 10., 20., 30.])), (10., False))

    def test_replicates_require_distinct_seeds_and_include_unobserved_contacts(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            runs = []
            for seed, measure in ((1, 0.32), (2, 0.24), (3, None)):
                run = root / str(seed)
                run.mkdir()
                evidence = run / "sampling-precision.json"
                metrics = [] if measure is None else [{
                    "id": "hbond:1:4", "kind": "hydrogen_bond_occupancy", "unit": "fraction",
                    "mean": measure, "target_halfwidth": 0.1,
                }]
                write_json(evidence, {
                    "schema_version": 1, "system_fingerprint": "same", "seed": seed,
                    "coordinate_sha256": str(seed), "observables": metrics,
                })
                runs.append({"run": str(run), "passed": True,
                             "sampling_precision": {"report": str(evidence), "sha256": digest_file(evidence)}})
            result = combine_sampling_replicates(runs)
            self.assertTrue(result["passed"])
            self.assertEqual(result["observables"][0]["replicate_means"], [0.32, 0.24, 0.])
            self.assertEqual(result["observables"][0]["runs_without_observed_contact"], 1)
            self.assertFalse(combine_sampling_replicates([runs[0], runs[0]])["passed"])
            third = Path(runs[2]["sampling_precision"]["report"])
            write_json(third, {"schema_version": 1, "system_fingerprint": "same", "seed": 2})
            self.assertIn("sampling report hash", combine_sampling_replicates(runs)["reasons"][0])
            runs[2]["sampling_precision"]["sha256"] = digest_file(third)
            result = combine_sampling_replicates(runs)
            self.assertFalse(result["passed"])
            self.assertIn("distinct recorded random seeds", result["reasons"][0])
