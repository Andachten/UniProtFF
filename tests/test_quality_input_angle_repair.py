"""Protect input geometry repair from masking unrelated poor angles."""

from types import SimpleNamespace
import unittest

import numpy as np
import openmm as mm
from openmm import app, unit

from uniprotff.quality import _geometry_checks


class InputAngleRepairTests(unittest.TestCase):
    def test_only_observed_outliers_with_clear_native_improvement_are_exempted(self):
        topology = app.Topology()
        chain = topology.addChain("A")
        system = mm.System()
        force = mm.HarmonicAngleForce()
        source = {}
        before, after = [], []
        cases = [(56, 119), (56, 117), (25, 74), (45, 79), (56, 117)]
        for group, (initial, final) in enumerate(cases):
            residue = topology.addResidue("ALA", chain)
            for name in ("C1", "C2", "C3"):
                atom = topology.addAtom(name, app.element.carbon, residue)
                system.addParticle(12)
                source[atom.index] = {"chain": "A", "residue": str(group + 1), "atom": name}
            first = 3 * group
            force.addAngle(first, first + 1, first + 2, 117 * unit.degree, 100.0)
            center = 5 * group
            for coordinates, angle in ((before, initial), (after, final)):
                radians = np.deg2rad(angle)
                coordinates.extend([[center + 1, 0, 0], [center, 0, 0],
                                    [center + np.cos(radians), np.sin(radians), 0]])
        # The second group includes a recovered atom. The last group is ambiguous.
        del source[5]
        force.addAngle(12, 13, 14, 120 * unit.degree, 100.0)
        system.addForce(force)
        model = SimpleNamespace(topology=topology, system=system, source_atoms=source,
                                provenance={}, coordination_pairs=[])
        pair = (np.asarray(before), np.asarray(after))
        default = _geometry_checks(model, *pair)
        measured = _geometry_checks(model, *pair, angle_repair_limit_degrees=40.0)
        self.assertNotIn("input_angle_repair", default)
        self.assertEqual(measured["angle_drift_degrees"], default["angle_drift_degrees"])
        self.assertEqual(measured["angle_error_degrees"], default["angle_error_degrees"])
        repair = measured["input_angle_repair"]
        fixed, = repair["accepted"]
        self.assertEqual(fixed["atoms"], [0, 1, 2])
        self.assertAlmostEqual(fixed["input_degrees"], 56)
        self.assertAlmostEqual(fixed["target_degrees"], 117)
        self.assertAlmostEqual(fixed["final_degrees"], 119)
        self.assertEqual(fixed["source_atoms"], [source[index] for index in range(3)])
        self.assertEqual(repair["remaining_angle_drift_degrees"]["count"], 4)
        self.assertAlmostEqual(repair["remaining_angle_drift_degrees"]["max"], 61)
