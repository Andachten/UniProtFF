from pathlib import Path
import unittest

import numpy as np
import openmm as mm
from openmm import unit
import parmed
from parmed.topologyobjects import Atom, AtomType

from uniprotff._native_charmm_protein import (
    _check_geometry, _restore_ordinary_self_lj14, assemble_charmm_special, native_charmm_residue_catalog,
)
from uniprotff._native_charmm_residues import NATIVE_RESIDUES, resolve_native_residue
from uniprotff.topology import _read_topology


ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
PSFGEN = ROOT / ".local/psfgen-1.0.5/bin/python"
CHARMM = ROOT / "downloads/forcefields/charmm-feb26/toppar/par_all36m_prot.prm"


def prepare(source, topology, positions, records):
    return assemble_charmm_special(
        source, topology, positions, records, model_number=1, cutoff=1.2,
        padding=None, salt=0.0, neutralize=True, positive="Na+", negative="Cl-",
    )


class NativeCharmmNcaaTests(unittest.TestCase):
    def test_catalog_distinguishes_d_cysteine_methyllysine_and_d_histidine(self):
        catalog = native_charmm_residue_catalog()
        self.assertEqual(len(catalog), 30)
        self.assertEqual(catalog["DCY"]["stereocenters"][0]["ccd_cip"], "S")
        self.assertEqual(catalog["DCY"]["stereocenters"][0]["signed_volume_sign"], -1)
        self.assertEqual([catalog[code]["charge_e"] for code in ("MLZ", "MLY", "M3L", "ALY")], [1, 1, 1, 0])
        self.assertEqual(resolve_native_residue("DHI", [])[1:3], ("DHSP", 1))
        self.assertEqual(resolve_native_residue("DHI", ["HD1"])[1:3], ("DHSD", 0))
        self.assertEqual(resolve_native_residue("DHI", ["HE2"])[1:3], ("DHSE", 0))
        self.assertNotIn("SAR", catalog)
        self.assertNotIn("AIB", catalog)

    def test_d_isoleucine_sidechain_epimer_is_rejected(self):
        topology, positions, *_ = _read_topology(DATA / "charmm_ncaa_d_series.cif", 1, None)
        residue, = (residue for residue in topology.residues() if residue.name == "DIL")
        atoms = {atom.name: atom.index for atom in residue.atoms()}
        xyz = np.asarray(positions.value_in_unit(unit.angstrom)).copy()
        _check_geometry(residue, xyz, NATIVE_RESIDUES["DIL"])
        xyz[atoms["CG1"]] = 2 * xyz[atoms["CB"]] - xyz[atoms["CG1"]]
        with self.assertRaisesRegex(ValueError, r"CB: observed geometry contradicts"):
            _check_geometry(residue, xyz, NATIVE_RESIDUES["DIL"])

    def test_extra_inter_residue_bond_needs_a_native_patch(self):
        source = DATA / "chemistry_dal_aly.cif"
        topology, positions, records, *_ = _read_topology(source, 1, None)
        a, = (atom for atom in topology.atoms() if atom.residue.name == "DAL" and atom.name == "CB")
        b, = (atom for atom in topology.atoms() if atom.residue.name == "ALY" and atom.name == "NZ")
        topology.addBond(a, b)
        with self.assertRaisesRegex(ValueError, r"requires a matched patch for explicit link"):
            prepare(source, topology, positions, records)

    @unittest.skipUnless(PSFGEN.is_file() and CHARMM.is_file(), "requires official CHARMM files and local PSFGen")
    def test_curated_l_sites_preserve_native_charge_and_source_alias(self):
        source = DATA / "charmm_ncaa_l_series.cif"
        topology, positions, records, *_ = _read_topology(source, 1, None)
        result = prepare(source, topology, positions, records)
        sites = result.provenance["native_protein"]["site_templates"]
        self.assertEqual([site["code"] for site in sites], ["DAL", "HYP", "NLE", "MLZ", "MLY", "M3L", "ALY"])
        self.assertEqual([round(site["total_residue_charge_e"]) for site in sites], [0, 0, 0, 1, 1, 1, 0])
        self.assertTrue(all(site["cmap_grid_size"] == 24 for site in sites))
        mapped, = (i for i, row in result.source_atoms.items()
                   if row["resname"] == "HYP" and row["atom"] == "OD1")
        self.assertEqual(list(result.topology.atoms())[mapped].name, "OE")

    def test_only_tenfold_unit_error_from_temporary_self_nbfix_is_restored(self):
        for name, rmin, epsilon, number in (("NH1", 1.55, 0.2, 7), ("FGR1", 1.7, 0.12, 9)):
            with self.subTest(atom_type=name):
                atom_type = AtomType(name, 1, 16.0, number)
                atom_type.set_lj_params(epsilon, rmin)
                psf = parmed.Structure()
                system = mm.System()
                nonbonded = mm.NonbondedForce()
                for _ in range(2):
                    atom = Atom(name=name, type=name, atomic_number=number, mass=16.0)
                    atom.atom_type = atom_type
                    psf.add_atom(atom, "MOL", 1)
                    system.addParticle(16.0)
                    nonbonded.addParticle(0.0, 0.30, 0.0)
                sigma = 2 * rmin / (2**(1 / 6))
                index = nonbonded.addException(0, 1, 0.1, 0.1 * sigma * unit.angstrom,
                                               epsilon * unit.kilocalorie_per_mole)
                system.addForce(nonbonded)
                corrections = _restore_ordinary_self_lj14(psf, system)
                self.assertEqual(len(corrections), 1)
                _, _, qprod, actual, depth = nonbonded.getExceptionParameters(index)
                self.assertAlmostEqual(actual.value_in_unit(unit.angstrom), sigma)
                self.assertAlmostEqual(depth.value_in_unit(unit.kilocalorie_per_mole), epsilon)
                self.assertAlmostEqual(qprod.value_in_unit(unit.elementary_charge**2), 0.1)
                self.assertEqual(_restore_ordinary_self_lj14(psf, system), [])
                atom_type.add_nbfix(name, 2 * rmin, epsilon, 2 * rmin, epsilon)
                nonbonded.setExceptionParameters(index, 0, 1, qprod, 0.1 * sigma * unit.angstrom, depth)
                self.assertEqual(_restore_ordinary_self_lj14(psf, system), [])
