"""Regression tests for periodic engine coverage and atomwise force comparison."""

from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import openmm as mm

from uniprotff._periodic_openmm import constraint_groups, tangent_forces
from uniprotff.energy_parity import GROUPS, run_energy_parity
from uniprotff.periodic_energy_parity import _mesh, _pair_checks
from uniprotff.storage import digest_file
from uniprotff.topology import assemble_topology, export_topology


_ROOT = Path(__file__).resolve().parents[1]


class PeriodicParityTests(unittest.TestCase):
    def test_shared_mesh_excludes_amber_unsupported_prime_factors(self):
        # The shortest real FFT grid instead of the complex-FFT-friendly 42.
        self.assertEqual(_mesh(np.diag([2.48, 2.48, 2.48]), 0.060), (48, 48, 48))

    def test_constraint_tangent_removes_radial_force_from_unequal_masses(self):
        system = mm.System()
        masses = np.array([16.0, 1.0])
        for mass in masses:
            system.addParticle(float(mass))
        system.addConstraint(0, 1, 0.1)
        frame = np.array([[0, 0, 0], [0.1, 0, 0]])
        left = np.array([[2.0, 3.0, 1.0], [4.0, 1.0, 2.0]])
        right = left + np.array([[80.0, 0, 0], [-80.0, 0, 0]])
        projected = tangent_forces([left, right], frame, masses, constraint_groups(system))
        np.testing.assert_allclose(projected[0], projected[1], atol=1e-13)
        self.assertAlmostEqual(projected[0, 0, 0] / masses[0], projected[0, 1, 0] / masses[1])

    def test_single_atom_failure_survives_system_size_scaling_and_coverage(self):
        shared = {name: 0.0 for name in (*GROUPS, "total")}
        names = ("gromacs", "openmm")
        energies = {name: [shared] for name in names}
        raw = {"gromacs": np.array([[[100_000.0, 0, 0], [0, 0, 0], [0, 1, 0]]]),
               "openmm": np.array([[[100_000.0, 0, 0], [0, 0, 0], [0, 0, 0]]])}
        refinement = {name: np.zeros_like(array) for name, array in raw.items()}
        noise = {name: {"energy_kj_mol": [shared], "constraint_tangent_kj_mol_nm": [{"rms": 0.0, "max": 0.0}]}
                 for name in names}
        compared = _pair_checks(energies, raw, raw, refinement, noise, np.arange(3), names, True)
        self.assertEqual(compared["status"], "failed")
        self.assertEqual(compared["frames"][0]["forces_kj_mol_nm"]["normalized_worst_atom_index"], 2)
        partial = _pair_checks(energies, raw, raw, refinement, noise, np.arange(3), names, False)
        self.assertEqual(partial["status"], "incompatible_hamiltonian")
        self.assertIsNone(partial["frames"][0]["forces_kj_mol_nm"]["passed"])

    def test_native_three_engine_periodic_opc(self):
        gmx, amber = _ROOT / ".local/gromacs-2026.4/bin/gmx", _ROOT / ".local/bin/pmemd26"
        if not gmx.is_file() or not amber.is_file():
            self.skipTest("requires project GROMACS 2026.4 and Amber 26 PMEMD")
        self.addCleanup(random.setstate, random.getstate())
        random.seed(2026)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            topology = assemble_topology(
                _ROOT / "tests/data/chemistry_ala_tripeptide.pdb", forcefield="ff19sb",
                solvent_padding_nm=1.24, ionic_strength_molar=0.15, cutoff_nm=1.0,
            )
            export_topology(topology, root / "exports")
            report = run_energy_parity(root / "exports", root / "parity", gmx=gmx, pmemd=amber, periodic=True)
            self.assertTrue(report["passed"], report["reasons"])
            self.assertEqual(set(report["engines"]), {"gromacs", "openmm", "amber"})
            self.assertEqual(report["hamiltonian"]["boundary"], "periodic")
            self.assertGreater(len(report["coordinates"]["virtual_site_indices"]), 0)
            self.assertEqual(report["engines"]["gromacs"]["refined"]["pme_grid"], [48, 48, 48])
            for comparison in report["comparisons"].values():
                self.assertEqual(len(comparison["frames"]), 3)
                self.assertEqual(comparison["status"], "passed")
                self.assertTrue(comparison["frames"][2]["total_relative_to_first_frame"]["passed"])
            first = report["comparisons"]["amber/openmm"]["frames"][0]["forces_kj_mol_nm"]
            self.assertGreater(first["raw"]["rms"], first["constraint_tangent"]["rms"])
            forces = root / "parity" / report["forces"]["artifact"]
            self.assertEqual(digest_file(forces), report["forces"]["sha256"])
            with np.load(forces) as payload:
                self.assertEqual(payload["amber_native_kj_mol_nm"].shape,
                                 (3, report["coordinates"]["atom_count"], 3))
