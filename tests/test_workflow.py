import json
import os
import tempfile
import unittest
from pathlib import Path

import gemmi

from uniprotff.orca import OrcaSettings, load_xyz, prepare_job, run_job
from uniprotff.structures import inspect_structure, isolate_residue


WATER = Path(__file__).parent / "data" / "water.pdb"
ORCA = os.environ.get("UNIPROTFF_ORCA")


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_inspect_and_map_pdb_and_mmcif(self):
        cif = self.root / "water.cif"
        gemmi.read_structure(str(WATER)).make_mmcif_document().write_file(str(cif))
        for source in (WATER, cif):
            with self.subTest(source=source):
                report = inspect_structure(source)
                self.assertEqual(report["residue_counts"], {"water": 1})
                self.assertEqual(report["residues"][0]["chain"], "A")
                self.assertEqual(report["residues"][0]["residue"], "1")
                atoms = isolate_residue(source, chain_name="A", seqid="1")
                job = self.root / source.suffix[1:]
                prepare_job(job, atoms, source, OrcaSettings(0, 1))
                mapping = json.loads((job / "atom-map.json").read_text())
                self.assertEqual([atom["qm_index"] for atom in mapping["atoms"]], [0, 1, 2])
                self.assertEqual([atom["source"]["atom"] for atom in mapping["atoms"]], ["O", "H1", "H2"])

    def test_cross_residue_conect_requires_cluster(self):
        linked = self.root / "linked.pdb"
        lines = WATER.read_text().splitlines()
        second = lines[0].replace("    1", "    4", 1).replace("A   1", "A   2").replace("0.000", "2.000", 1)
        linked.write_text("\n".join([*lines[:-1], second, "CONECT    1    4", "END", ""]))
        report = inspect_structure(linked)
        self.assertEqual(report["connections"][0]["source"], "CONECT")
        with self.assertRaisesRegex(ValueError, "external Conect connection"):
            isolate_residue(linked, chain_name="A", seqid="1")

    def test_xyz_provenance_and_electronic_state_check(self):
        xyz = self.root / "water.xyz"
        xyz.write_text("3\nwater\nO 0 0 0\nH 0.958 0 0\nH -0.240 0.928 0\n")
        atoms = load_xyz(xyz)
        self.assertEqual(atoms[2].source, {"xyz_atom_index": 3})
        job = self.root / "invalid"
        with self.assertRaisesRegex(ValueError, "incompatible"):
            prepare_job(job, atoms, xyz, OrcaSettings(0, 2))
        self.assertFalse(job.exists())

    def test_edits_to_prepared_input_are_detected(self):
        atoms = isolate_residue(WATER, chain_name="A", seqid="1")
        job = self.root / "changed"
        prepare_job(job, atoms, WATER, OrcaSettings(0, 1))
        (job / "job.inp").write_text("changed input\n")
        with self.assertRaisesRegex(ValueError, "differs from the prepared job"):
            run_job(job, None)

    @unittest.skipUnless(ORCA, "set UNIPROTFF_ORCA for the real ORCA integration test")
    def test_real_orca_modes_and_completed_job_reuse(self):
        atoms = isolate_residue(WATER, chain_name="A", seqid="1")
        for mode in ("energy", "opt", "opt-freq"):
            with self.subTest(mode=mode):
                job = self.root / mode
                settings = OrcaSettings(0, 1, method="HF", basis="STO-3G", task=mode)
                prepare_job(job, atoms, WATER, settings)
                result = run_job(job, Path(ORCA), timeout=60)
                self.assertFalse(result["reused"])
                self.assertAlmostEqual(result["energy_hartree"], -74.96, delta=0.02)
                self.assertEqual(result["geometry_optimization_converged"], None if mode == "energy" else True)
                if mode == "opt-freq":
                    self.assertTrue((job / result["artifacts"]["job.hess"]).is_file())
                    self.assertEqual(len(result["ir_wavenumbers_cm-1"]), 3)
                self.assertTrue(run_job(job, None)["reused"])


if __name__ == "__main__":
    unittest.main()
