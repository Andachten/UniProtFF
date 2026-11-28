import unittest

import numpy as np
import openmm as mm
import parmed
from parmed.topologyobjects import Atom, Bond, BondType, ExtraPoint

from uniprotff._topology_openmm import _connect_water_sites


class WaterVirtualSiteTests(unittest.TestCase):
    def test_imported_amber_water_retains_native_oxygen_virtual_site_bond(self):
        structure = parmed.Structure()
        atoms = (
            Atom(name="O", atomic_number=8, mass=16),
            Atom(name="H1", atomic_number=1, mass=1),
            Atom(name="H2", atomic_number=1, mass=1),
            ExtraPoint(name="M", mass=0),
        )
        system = mm.System()
        for atom in atoms:
            structure.add_atom(atom, "HOH", 1)
            system.addParticle(atom.mass)
        weights = (0.7045587810585758, 0.1477206094707121, 0.1477206094707121)
        system.setVirtualSite(3, mm.ThreeParticleAverageSite(0, 1, 2, *weights))
        structure.coordinates = np.array([[0, 0, 0], [0.85, 0.55, 0], [0.85, -0.55, 0], [0.15, 0, 0]])
        oxygen, _, _, extra = atoms
        native = Bond(oxygen, extra, type=BondType(50, 0.15939833))
        structure.bonds.append(native)
        _connect_water_sites(structure, system)
        self.assertEqual(list(structure.bonds), [native])
        self.assertEqual(native.type.req, 0.15939833)
        self.assertEqual(native.type.k, 50)
        np.testing.assert_allclose(extra.weights, weights, rtol=0, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
