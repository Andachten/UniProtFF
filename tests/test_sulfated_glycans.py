"""Check sulfated sugar recognition and stereo against the deposited 1AXM glycan."""

from collections import Counter
from pathlib import Path
import unittest

import numpy as np
from openmm import unit

from uniprotff._glycosylation import _amber_environment, glycan_links
from uniprotff._sulfated_glycans import validate_gag_geometry
from uniprotff.quality import _geometry_checks
from uniprotff.topology import _read_topology, assemble_topology


# This fixture preserves the experimental coordinates and explicit links of 1AXM chain G.
SOURCE = Path(__file__).parent / "data" / "1axm-chain-g.cif"


class SulfatedGlycanTests(unittest.TestCase):
    def setUp(self):
        self.topology, self.positions, *_ = _read_topology(SOURCE, 1, None)
        self.links = glycan_links(self.topology)

    def test_sulfation_sites_use_the_deposited_scaffold(self):
        self.assertEqual(len(self.links), 4)
        sites = validate_gag_geometry(self.topology, self.positions, self.links)
        self.assertEqual(Counter(modification.kind for _, _, modification in sites), {
            "N-sulfation": 3, "6-O-sulfation": 3, "2-O-sulfation": 2,
        })

    def test_inconsistent_iduronate_stereochemistry_is_rejected(self):
        iduronate = next(r for r in self.topology.residues() if r.name == "IDS")
        indices = {atom.name: atom.index for atom in iduronate.atoms()}
        positions = np.array(self.positions.value_in_unit(unit.angstrom))
        center, carboxyl = indices["C5"], indices["C6"]
        positions[carboxyl] = 2 * positions[center] - positions[carboxyl]
        with self.assertRaisesRegex(ValueError, "CCD stereochemistry at G:2:IDS/C5"):
            validate_gag_geometry(self.topology, positions * unit.angstrom, self.links)

    def test_amber_preserves_sulfate_scaffold_charge_and_source_coordinates(self):
        try:
            _amber_environment()
        except ValueError as error:
            self.skipTest(str(error))
        topology = assemble_topology(SOURCE, forcefield="ff19sb")
        model = topology.provenance["glycosylation"]
        self.assertAlmostEqual(model["gag_charge_e"], -10)
        self.assertAlmostEqual(topology.charge_e, -10)
        self.assertEqual(len(model["links"]), 4)
        self.assertEqual(len(model["modifications"]), 8)
        self.assertEqual([r.name for r in topology.structure.residues].count("SO3"), 8)
        self.assertEqual([r.name for r in topology.structure.residues].count("ROH"), 1)
        self.assertTrue(all(x["patch"] == "SO3" for x in model["modifications"]))
        corrections = {x["anchor"]: round(x["delta_charge_e"], 3) for x in model["sulfation_charge_adjustments"]}
        self.assertEqual(corrections, {"N2": -0.091, "O2": 0.031, "O6": 0.031})
        self.assertEqual(len(topology.source_atoms), self.topology.getNumAtoms())
        xyz = topology.positions_angstrom
        geometry = _geometry_checks(topology, xyz, xyz)
        self.assertGreater(geometry["angle_error_degrees"]["count"], geometry["angle_drift_degrees"]["count"])

