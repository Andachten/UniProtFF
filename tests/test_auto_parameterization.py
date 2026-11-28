from pathlib import Path
import unittest

from uniprotff.auto_parameterization import missing_template
from uniprotff.topology import assemble_topology


DATA = Path(__file__).with_name("data")


class AutomaticParameterizationTests(unittest.TestCase):
    def test_only_missing_template_changes_assignment_strategy(self):
        error = "No template found for chainid <A> resid <5> resname <EOH> (residue index within topology 4)."
        self.assertEqual(missing_template(error), {"chain": "A", "id": "5", "name": "EOH"})
        self.assertIsNone(missing_template("multiple incompatible atom mappings in EOH"))

    def test_native_amber_d_alanine_uses_mirrored_cmap(self):
        ir = assemble_topology(DATA / "chemistry_d_ala_tripeptide.pdb")
        residue = list(ir.topology.residues())[1]
        self.assertEqual(residue.name, "DAL")
        site, = ir.provenance["d_alanine"]
        self.assertEqual(site["cmap_grid_size"], 24)
        self.assertLess(site["chiral_volume_angstrom3"], -1.0)
        self.assertEqual(site["site"]["resname"], "DAL")


if __name__ == "__main__":
    unittest.main()
