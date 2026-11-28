from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gemmi
from openmm import CMAPTorsionForce

from uniprotff._native_charmm_protein import assemble_charmm_special, has_native_charmm_residues
from uniprotff.topology import _read_topology


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "data" / "chemistry_dal_aly.cif"
PSFGEN = ROOT / ".local/psfgen-1.0.5/bin/python"
CHARMM = ROOT / "downloads/forcefields/charmm-feb26/toppar/par_all36m_prot.prm"


def build(source):
    topology, positions, identities, *_ = _read_topology(source, 1, None)
    return assemble_charmm_special(source, topology, positions, identities, model_number=1, cutoff=1.2,
                                   padding=None, salt=0., neutralize=True, positive="Na+", negative="Cl-")


class NativeCharmmProteinTests(unittest.TestCase):
    @unittest.skipUnless(PSFGEN.is_file() and CHARMM.is_file(), "requires the project-local official CHARMM sources and PSFGen")
    def test_native_dal_and_aly_have_exact_internal_cmap(self):
        result = build(FIXTURE)
        self.assertTrue(has_native_charmm_residues(result.topology))
        sites = result.provenance["native_protein"]["site_templates"]
        self.assertEqual([(r["code"], r["native_template"], r["alpha_carbon_type"]) for r in sites],
                         [("DAL","DALA","CTD1"),("ALY","ALY","CT1")])
        self.assertEqual([r["cmap_grid_size"] for r in sites], [24, 24])
        self.assertTrue(all(abs(r["total_residue_charge_e"]) < 1e-8 for r in sites))
        self.assertEqual(sum(f.getNumTorsions() for f in result.system.getForces() if isinstance(f,CMAPTorsionForce)), 2)
        self.assertTrue(any(source["resname"]=="ALY" and source["atom"]=="CH3" for source in result.source_atoms.values()))

    def test_incorrect_dal_stereochemistry_is_reported_before_parameterization(self):
        with TemporaryDirectory() as location:
            raw = gemmi.read_structure(str(FIXTURE))
            site = next(r for chain in raw[0] for r in chain if r.name=="DAL")
            ca, cb = (site[k][0].pos for k in ("CA","CB"))
            site["CB"][0].pos = gemmi.Position(2*ca.x-cb.x, 2*ca.y-cb.y, 2*ca.z-cb.z)
            path = Path(location) / "wrong-chirality.cif"
            raw.make_mmcif_document().write_file(str(path))
            with self.assertRaisesRegex(ValueError,"contradicts the CCD stereochemistry"):
                build(path)


if __name__ == "__main__":
    unittest.main()
