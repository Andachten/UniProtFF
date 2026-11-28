"""Regressions for real Amber ncAA records that require special export handling."""

import unittest
from types import SimpleNamespace

import numpy as np

from openmm import NonbondedForce, PeriodicTorsionForce, System, app
from parmed import Atom, Structure
from parmed.topologyobjects import Cmap, CmapType

from uniprotff._native_protein import has_native_amber_residues, native_amber_residue_catalog
from uniprotff.native import _normalize_zero_torsions
from uniprotff.quality import _d_stereochemistry_checks
from uniprotff.topology import _sum_colocated_cmaps


class NativeNcaaExportTests(unittest.TestCase):
    def test_ccd_codes_do_not_reuse_unrelated_leap_labels(self):
        residues = native_amber_residue_catalog()
        self.assertEqual(residues["4CF"]["native_residue"], "CYF")
        self.assertEqual(residues["4II"]["native_residue"], "AZF")
        for code, expected in (("4CF", True), ("4II", True), ("CYF", False), ("AZF", False), ("S1P", False)):
            topology = app.Topology()
            topology.addResidue(code, topology.addChain())
            with self.subTest(code=code):
                self.assertEqual(has_native_amber_residues(topology), expected)

    def test_zero_energy_leap_torsion_keeps_its_nonbonded_exception(self):
        system = System()
        for _ in range(4):
            system.addParticle(12)
        nonbonded = NonbondedForce()
        for _ in range(4):
            nonbonded.addParticle(0, 0.2, 0)
        index = nonbonded.addException(0, 3, 0.025, 0.2, 0.01)
        before = nonbonded.getExceptionParameters(index)
        system.addForce(nonbonded)
        torsions = PeriodicTorsionForce()
        torsions.addTorsion(0, 1, 2, 3, 0, 0, 0)
        system.addForce(torsions)
        self.assertEqual(_normalize_zero_torsions(system), 1)
        self.assertEqual(torsions.getTorsionParameters(0)[4], 1)
        self.assertEqual(nonbonded.getExceptionParameters(index), before)

    def test_additive_hyp_cmaps_share_path_with_sum_of_grids(self):
        structure = Structure()
        for index in range(5):
            structure.add_atom(Atom(name=f"C{index}", atomic_number=6, mass=12), "HYP", 1)
        first = CmapType(2, [1, 2, 3, 4])
        second = CmapType(2, [-1, -2, 5, 6])
        structure.cmap_types.extend((first, second))
        structure.cmap_types.claim()
        structure.cmaps.append(Cmap(*structure.atoms, type=first))
        structure.cmaps.append(Cmap(*structure.atoms, type=second))
        _sum_colocated_cmaps(structure)
        self.assertEqual(len(structure.cmaps), 1)
        self.assertEqual(list(structure.cmaps[0].type.grid), [0, 0, 8, 10])
        self.assertEqual(list(first.grid), [1, 2, 3, 4])

    def test_d_stereochemistry_gate_detects_inversion_after_minimization(self):
        site = {
            "site": {"chain": "A", "residue": "2", "resname": "DAL"},
            "stereocenters": [{"center": "CA", "ccd_cip": "R", "atom_indices": [0, 1, 2, 3],
                              "signed_volume_angstrom3": -1.728}],
        }
        topology = SimpleNamespace(provenance={"d_residues": [site]})
        expected = np.array([[0, 0, 0], [1.2, 0, 0], [0, 1.2, 0], [0, 0, -1.2]])
        inverted = expected.copy()
        inverted[3, 2] *= -1
        valid, = _d_stereochemistry_checks(topology, expected, expected, expected)
        wrong, = _d_stereochemistry_checks(topology, expected, inverted, inverted)
        self.assertTrue(valid["passed"])
        self.assertFalse(wrong["passed"])
        self.assertGreater(wrong["signed_volume_angstrom3"]["minimized"], 0)
