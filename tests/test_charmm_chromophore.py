"""Full protein CRO regression using the deposited neutral-state GFP structure."""

from pathlib import Path
import unittest

from uniprotff.topology import _read_topology, assemble_topology


class CharmmChromophoreTests(unittest.TestCase):
    def test_1c4f_preserves_the_whole_observed_gfp_and_native_link_terms(self):
        project = Path(__file__).resolve().parents[1]
        source = project / "downloads/pdb/1C4F.cif"
        if not source.is_file() or not (project / ".local/psfgen-1.0.5/bin/python").is_file():
            self.skipTest("requires deposited 1C4F coordinates and project PSFGen")
        native_root = project / "downloads/forcefields/charmm-feb26/toppar"
        if not (native_root / "stream/prot/toppar_all36_prot_modify_res.str").is_file():
            self.skipTest("requires the native CHARMM CRO release files")
        _, _, sources, *_ = _read_topology(source, 1, None)
        model = assemble_topology(source, forcefield="charmm36m", cutoff_nm=1.2)
        provenance = model.provenance["chromophore"]
        self.assertEqual(model.provenance["geometry_reference"], "observed_atom_coordinates")
        self.assertEqual(provenance["observed_heavy_atoms_mapped"], len(sources))
        self.assertEqual(provenance["crystallization_pH"], 4.6)
        site, = provenance["sites"]
        self.assertEqual((site["chain"], site["residue"]), ("A", "66"))
        self.assertEqual(site["flanking_cmaps"], [1, 1])
        self.assertEqual([term["force_kcal_mol_radian2"] for term in site["native_cro_impropers"]], [120, 20])
        links = [[model.source_atoms[atom]["atom"] for atom in pair] for pair in site["attachment_atom_indices"]]
        self.assertEqual(links, [["C", "N1"], ["C3", "N"]])
