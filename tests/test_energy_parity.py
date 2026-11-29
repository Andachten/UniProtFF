"""Regression coverage of native energy grouping and a shared wet frame."""

from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import openmm as mm
from openmm import unit

from uniprotff.energy_parity import _gromacs_energies, _openmm, run_energy_parity
from uniprotff.pipeline import validate_and_export
from uniprotff.topology import assemble_topology, export_topology, with_positions


_ROOT = Path(__file__).resolve().parents[1]
_GMX = _ROOT / ".local/gromacs-2026.4/bin/gmx"
_PMEMD = _ROOT / ".local/bin/pmemd26"
_TRIPEPTIDE = _ROOT / "tests/data/chemistry_ala_tripeptide.pdb"


class EnergyParityTests(unittest.TestCase):
    def test_empty_custom_torsion_is_ignored_but_populated_unknown_torsion_is_blocked(self):
        coordinates = np.asarray([[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0.1, 0.1, 0.1]])
        for populated in (False, True):
            with self.subTest(populated=populated):
                system = mm.System()
                for _ in coordinates:
                    system.addParticle(12.0)
                force = mm.CustomTorsionForce("k*(theta-theta0)^2")
                force.addPerTorsionParameter("k")
                force.addPerTorsionParameter("theta0")
                if populated:
                    force.addTorsion(0, 1, 2, 3, [10.0, 0.0])
                system.addForce(force)
                report, _, unknown = _openmm(system, coordinates, {})
                if populated:
                    self.assertEqual(unknown, ["CustomTorsionForce (CustomTorsionForce)"])
                else:
                    self.assertEqual(unknown, [])
                    self.assertEqual(report["grouped_kj_mol"]["total"], 0.0)

    def test_gromacs_energy_dump_reports_unmatched_terms_and_ignores_banner(self):
        dump = """energy components:
    0  Bond                     (kJ/mol)
    1  LJ (SR)                  (kJ/mol)
    2  Position Rest.           (kJ/mol)
    3  Potential                (kJ/mol)

               Component        Energy    Av. Energy    Sum Energy
                    Bond   5.00000e+00
                 LJ (SR)  -1.00000e+00
          Position Rest.   1.00000e+01
               Potential   1.40000e+01
                       :-) GROMACS - gmx dump, 2026.4 (-:
"""
        report, unknown = _gromacs_energies(dump)
        self.assertEqual(report["grouped_kj_mol"]["bond"], 5)
        self.assertEqual(report["grouped_kj_mol"]["lj"], -1)
        self.assertEqual(report["grouped_kj_mol"]["total"], 14)
        self.assertEqual(unknown, ["Position Rest."])

    @unittest.skipUnless(_GMX.is_file() and _PMEMD.is_file(), "requires project GROMACS 2026.4 and Amber 26")
    def test_native_energy_parity_on_solvated_tripeptide(self):
        self.addCleanup(random.setstate, random.getstate())
        for family in ("ff19sb", "charmm36m"):
            with self.subTest(family=family), TemporaryDirectory() as temporary:
                output = Path(temporary)
                random.seed(2026)
                topology = assemble_topology(_TRIPEPTIDE, forcefield=family, solvent_padding_nm=0.8)
                build = validate_and_export(topology, output, quality_options={"steps": 0})
                self.assertTrue(build["passed"], build["quality_report"])
                exports = output / build["exports"]["directory"]
                report = run_energy_parity(exports, output / "parity", gmx=_GMX, pmemd=_PMEMD)
                self.assertTrue(report["passed"], report["reasons"])
                self.assertEqual(set(report["engines"]), {"gromacs", "amber", "openmm"})
                self.assertTrue(all(check["passed"] for check in report["terms"].values()))
                self.assertGreater(report["topology_features"]["cmaps"], 0)
                if family == "ff19sb":
                    self.assertGreater(report["coordinates"]["virtual_sites_recomputed"], 0)
                else:
                    self.assertGreater(report["topology_features"]["nonbonded_pair_overrides"], 0)
                    self.assertGreater(report["topology_features"]["urey_bradleys"], 0)

    @unittest.skipUnless(_GMX.is_file() and _PMEMD.is_file(), "requires project GROMACS 2026.4 and Amber 26")
    def test_native_near_linear_angle_disagreement_still_fails(self):
        self.addCleanup(random.setstate, random.getstate())
        random.seed(2026)
        topology = assemble_topology(_TRIPEPTIDE, forcefield="ff19sb")
        atom_indices = {atom.name: atom.index for atom in next(topology.topology.residues()).atoms()}
        first, center, last = (atom_indices[name] for name in ("CA", "CB", "HB1"))
        coordinates = np.array(topology.positions.value_in_unit(unit.angstrom))
        axis = coordinates[first] - coordinates[center]
        axis /= np.linalg.norm(axis)
        perpendicular = np.cross(axis, [1, 0, 0])
        perpendicular /= np.linalg.norm(perpendicular)
        length = np.linalg.norm(coordinates[last] - coordinates[center])
        radians = np.deg2rad(179)
        coordinates[last] = coordinates[center] + length * (
            np.cos(radians) * axis + np.sin(radians) * perpendicular
        )
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            export_topology(with_positions(topology, coordinates * unit.angstrom), output / "exports")
            report = run_energy_parity(output / "exports", output / "parity", gmx=_GMX, pmemd=_PMEMD)
        self.assertEqual(report["status"], "failed", report["reasons"])
        angle = report["terms"]["angle_and_urey_bradley"]
        self.assertFalse(angle["passed"])
        self.assertGreater(angle["spread_kj_mol"], angle["tolerance_kj_mol"])
        diagnostic = report["diagnostics"]["pmemd_near_linear_angles"]
        self.assertLess(abs(diagnostic["residual_kj_mol"]), angle["tolerance_kj_mol"])
        changed, = [row for row in diagnostic["affected_angles"] if row["names"] == ["CA", "CB", "HB1"]]
        self.assertAlmostEqual(changed["angle_degrees"], 179, places=4)
