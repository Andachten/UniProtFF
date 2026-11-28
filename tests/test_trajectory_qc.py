"""Regression coverage of physical trajectory checks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from uniprotff.trajectory_qc import _distance_rows, _measurements, _thermo


class TrajectoryQCTests(unittest.TestCase):
    def test_distinguishes_covalent_metal_bonds_from_exchangeable_contacts(self):
        topology = {
            "atoms": [
                {"index": 0, "atomic_number": 30, "residue": 0},
                {"index": 1, "atomic_number": 7, "residue": 1},
                {"index": 2, "atomic_number": 8, "residue": 2},
            ],
            "bonds": [{"atoms": [1, 0], "length_angstrom": 2, "k_kcal_mol_angstrom2": 100}],
            "coordination_pairs": [[0, 1], [0, 2]],
        }
        measurements = _measurements(topology)
        self.assertEqual([row["kind"] for row in measurements], ["bonded_coordination", "nonbonded_coordination"])
        with TemporaryDirectory() as temporary:
            values = Path(temporary) / "distances.xvg"
            values.write_text("0.000 0.200 0.210\n10.000 0.410 0.500\n")
            schedule = {"trajectory_stride_steps": 5000, "dt_ps": 0.002,
                        "trajectory_frames": 2, "first_time_ps": 0.0}
            summary, pairs, outliers = _distance_rows(values, measurements, schedule, 300.0)
        self.assertEqual(summary["failed_covalent_pairs"], 1)
        self.assertIs(pairs[0]["passed"], False)
        self.assertIsNone(pairs[1]["passed"])
        self.assertEqual(pairs[1]["max_angstrom"], 5.0)
        self.assertFalse(outliers)

    def test_pressure_noise_is_reported_and_missing_samples_are_detected(self):
        with TemporaryDirectory() as temporary:
            values = Path(temporary) / "thermo.xvg"
            values.write_text("0.000 -1500 300 -2000 1013\n10.000 -1550 302 2010 997\n")
            settings = {"nstenergy": 5000, "ref-t": 300, "ref-p": 1}
            summary, issues = _thermo(values, settings, 10.0, 0.002)
            self.assertFalse(issues)
            self.assertEqual(summary["observables"]["Pressure"]["min"], -2000)
            self.assertEqual(summary["observables"]["Pressure"]["standard_deviation"], 2005)
            _, issues = _thermo(values, settings, 20.0, 0.002)
            self.assertTrue(any("sampling schedule" in reason for reason in issues))
