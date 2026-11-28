"""Exercise a native typed NBFIX pair whose diagonal is shared by another type."""

import unittest

import parmed
from parmed.topologyobjects import Atom, AtomType

from uniprotff._charmm_glycans import _native_psf_system
from uniprotff._topology_openmm import KCAL_TO_KJ, SIGMA_TO_RMIN, read_charmm_lj


class NativeCharmmNbfixTests(unittest.TestCase):
    def test_later_type_retains_nbfix_after_equal_diagonal_type(self):
        plain = AtomType("O", 1, 16.0, 8)
        carboxylate = AtomType("OC", 2, 16.0, 8)
        guanidinium = AtomType("NC2", 3, 14.0, 7)
        plain.set_lj_params(-0.12, 1.7)
        carboxylate.set_lj_params(-0.12, 1.7)
        guanidinium.set_lj_params(-0.20, 1.85)
        epsilon, radius = 0.154919, 3.637
        carboxylate.add_nbfix(guanidinium.name, radius, epsilon)
        guanidinium.add_nbfix(carboxylate.name, radius, epsilon)
        structure = parmed.Structure()
        for index, parameters in enumerate((plain, carboxylate, guanidinium), start=1):
            atom = Atom(name=parameters.name, type=parameters.name,
                        atomic_number=parameters.atomic_number, mass=parameters.mass)
            atom.atom_type = parameters
            structure.add_atom(atom, "ION", index)
        system = _native_psf_system(structure, 1.2)
        lj = read_charmm_lj(system)
        unmodified, patched, partner = lj.types
        self.assertNotEqual(unmodified, patched)
        ordinary_sigma, _ = lj.pair_parameters(unmodified, partner)
        nbfix_sigma, nbfix_epsilon = lj.pair_parameters(patched, partner)
        self.assertAlmostEqual(ordinary_sigma * 10 * SIGMA_TO_RMIN, plain.rmin + guanidinium.rmin)
        self.assertAlmostEqual(nbfix_sigma * 10 * SIGMA_TO_RMIN, radius)
        self.assertAlmostEqual(nbfix_epsilon / KCAL_TO_KJ, epsilon)
        self.assertEqual(plain.nbfix, {})
