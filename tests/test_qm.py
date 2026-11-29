"""ORCA regression tests for the artifacts consumed by parameter fitting."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from uniprotff.fitting import fit_cluster
from uniprotff.orca import MinimumNotFound, OrcaSettings, load_xyz, prepare_job, run_job
from uniprotff.qm_artifacts import DihedralScan
from uniprotff.qm_workflow import QmWorkflowOptions, run_qm_workflow
from uniprotff.slurm import SlurmOptions, SlurmPending


ORCA = os.environ.get("UNIPROTFF_ORCA")


class QuantumPolicyTests(unittest.TestCase):
    def test_unresolved_metal_state_stops_before_scheduling(self):
        cluster = {
            "schema_version": 1, "charge": 1, "multiplicity": 2,
            "electronic_state": {
                "charge_source": "sum of template formal charges",
                "spin_source": "metal geometry and oxidation prior",
                "metals": [{
                    "element": "Fe", "model_atom_index": 9, "confidence": "low",
                    "oxidation_state": 3, "multiplicity_candidates": [2, 4, 6],
                }],
            },
        }
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            with self.assertRaisesRegex(ValueError, "available evidence"):
                run_qm_workflow(cluster, root, None)
            state = json.loads((root / "qm-electronic-state.json").read_text())
            self.assertEqual(state["status"], "insufficient_evidence")
            self.assertEqual(len(state["issues"]), 2)
            self.assertFalse((root / "conformers").exists())

    def test_automatic_basis_uses_charge_and_coordination(self):
        for charge, bonded, expected in (
            (0, False, "def2-SVP"), (-1, False, "def2-SVPD"),
            (2, True, "def2-TZVP"), (-1, True, "def2-TZVPD"),
        ):
            cluster = {
                "schema_version": 1, "charge": charge,
                "bonds": [{"kind": "coordination"}] if bonded else [],
            }
            with self.subTest(charge=charge, bonded=bonded), tempfile.TemporaryDirectory() as scratch:
                root = Path(scratch)
                with patch("uniprotff.qm_workflow._run_workflow") as workflow:
                    run_qm_workflow(cluster, root, None)
                    self.assertEqual(workflow.call_args.args[2].basis, expected)
                    run_qm_workflow(cluster, root, None, options={"basis": "STO-3G"})
                    self.assertEqual(workflow.call_args.args[2].basis, "STO-3G")


@unittest.skipUnless(ORCA, "set UNIPROTFF_ORCA for real ORCA integration tests")
class OrcaArtifactTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.orca = Path(ORCA).resolve()
        self.water = self.root / "water.xyz"
        self.water.write_text("3\nwater\nO 0 0 0\nH 0.958 0 0\nH -0.24 0.928 0\n")

    def test_native_gfn2_and_real_esp(self):
        atoms = load_xyz(self.water)
        native = self.root / "native"
        prepare_job(native, atoms, self.water, OrcaSettings(0, 1, "Native-GFN2-xTB", None, "opt"))
        result = run_job(native, self.orca, timeout=60)
        self.assertAlmostEqual(result["energy_hartree"], -5.07, delta=0.02)
        self.assertTrue(result["geometry_optimization_converged"])

        esp = self.root / "esp"
        prepare_job(esp, atoms, self.water, OrcaSettings(0, 1, "HF", "STO-3G", "esp"))
        result = run_job(esp, self.orca, timeout=60)
        data = json.loads((esp / result["artifacts"]["esp.json"]).read_text())
        self.assertEqual(len(data["positions_angstrom"]), 3)
        self.assertEqual(data["elements"], ["O", "H", "H"])
        self.assertEqual((data["charge"], data["multiplicity"]), (0, 1))
        self.assertEqual(len(data["conformer_sha256"]), 64)
        self.assertTrue(run_job(esp, self.orca, timeout=60)["reused"])
        self.assertGreater(len(data["grid_bohr"]), 100)
        self.assertEqual(len(data["grid_bohr"]), len(data["potential_au"]))
        self.assertGreater(max(data["potential_au"]), min(data["potential_au"]))

    def test_relaxed_orca_scan_keeps_each_geometry(self):
        source = self.root / "peroxide.xyz"
        source.write_text("4\nperoxide\nH -0.35 0.90 0\nO 0 0 0\nO 1.46 0 0\nH 1.82 -0.4 0.8\n")
        job = self.root / "scan"
        settings = OrcaSettings(0, 1, "HF", "STO-3G", "scan", scan=DihedralScan((0, 1, 2, 3), (60, 90, 120)))
        prepare_job(job, load_xyz(source), source, settings)
        result = run_job(job, self.orca, timeout=60)
        data = json.loads((job / result["artifacts"]["scan.json"]).read_text())
        self.assertEqual(data["angles_degrees"], [60, 90, 120])
        self.assertEqual(data["atoms"], [0, 1, 2, 3])
        self.assertEqual(len(data["geometries_angstrom"]), 3)
        self.assertTrue(all(len(frame) == 4 for frame in data["geometries_angstrom"]))
        self.assertNotEqual(data["qm_energies_hartree"][0], data["qm_energies_hartree"][-1])

    def test_slurm_journal_reattaches_without_second_submission(self):
        job = self.root / "slurm"
        prepare_job(job, load_xyz(self.water), self.water, OrcaSettings(0, 1, "HF", "STO-3G", "energy"))
        options = SlurmOptions(poll_seconds=0.001)
        with patch("uniprotff.slurm._scheduler") as scheduler:
            scheduler.side_effect = lambda argv: subprocess.CompletedProcess(
                argv, 0, "2861\n" if argv[0] == "sbatch" else "RUNNING\n", ""
            )
            with self.assertRaises(SlurmPending):
                run_job(job, self.orca, timeout=0.01, slurm=options, retries=2)
            attempt = job / "attempts" / "0001"
            subprocess.run(["sh", "slurm.sh"], cwd=attempt, check=True, timeout=60)
            result = run_job(job, None, timeout=60, slurm=options)
            submissions = [call for call in scheduler.call_args_list if call.args[0][0] == "sbatch"]
        self.assertEqual(len(submissions), 1)
        self.assertEqual(result["slurm_job_id"], "2861")
        self.assertEqual(result["attempt"], "0001")

    def test_completed_quantum_stages_resume(self):
        atoms = load_xyz(self.water)
        cluster = {
            "schema_version": 1,
            "atoms": [
                {"element": atom.element, "position_angstrom": list(atom.position_angstrom), "source": atom.source}
                for atom in atoms
            ],
            "bonds": [{"atoms": [0, index], "kind": "covalent", "order": 1} for index in (1, 2)],
            "charge": 0,
            "multiplicity": 1,
            "torsions": [],
        }
        options = QmWorkflowOptions(
            method="HF", basis="STO-3G", esp_basis="STO-3G", keep_conformers=1, scan_points=0,
        )
        directory = self.root / "workflow"
        first = run_qm_workflow(cluster, directory, self.orca, options=options, timeout=60)
        second = run_qm_workflow(cluster, directory, None, options=options, timeout=60)
        self.assertEqual(first, second)
        self.assertEqual(len(list(directory.glob("conformers/*/*/attempts/*"))), 3)

    def test_stationary_point_is_recovered_then_reused(self):
        source = self.root / "ammonia.xyz"
        source.write_text(
            "4\nplanar ammonia\nN 0 0 0\nH 0 1 0\n"
            "H 0.866025403784 -0.5 0\nH -0.866025403784 -0.5 0\n"
        )
        atoms = load_xyz(source)
        job = self.root / "ammonia"
        prepare_job(job, atoms, source, OrcaSettings(0, 1, "HF", "STO-3G"))
        result = run_job(job, self.orca, timeout=60)
        self.assertEqual(result["vibrations"]["status"], "minimum")
        recovery = json.loads((job / result["minimum_recovery"]).read_text())
        self.assertLess(recovery["mode"]["frequency_cm1"], -50)
        self.assertEqual([branch["status"] for branch in recovery["branches"]], ["minimum"] * 2)
        self.assertTrue(run_job(job, None, timeout=60)["reused"])
        self.assertEqual(len(list(job.glob("attempts/*/mode-followup/*/attempts/*"))), 2)
        raw = job / recovery["source_hessian"]
        cluster = {
            "atoms": [{"element": atom.element, "position_angstrom": atom.position_angstrom} for atom in atoms]
        }
        with self.assertRaisesRegex(ValueError, "unsuitable for a local force-field minimum"):
            fit_cluster(cluster, hessian_path=raw)

    def test_linear_molecule_has_one_vibration(self):
        source = self.root / "h2.xyz"
        source.write_text("2\nHydrogen\nH 0 0 0\nH 0 0 0.75\n")
        job = self.root / "h2"
        prepare_job(job, load_xyz(source), source, OrcaSettings(0, 1, "HF", "STO-3G"))
        result = run_job(job, self.orca, timeout=60)
        self.assertEqual(result["vibrations"]["status"], "minimum")
        self.assertEqual(result["vibrations"]["vibrations_expected"], 1)
        self.assertGreater(result["vibrations"]["lowest_frequency_cm1"], 0)

    def test_changed_hessian_invalidates_the_completed_job(self):
        job = self.root / "water"
        prepare_job(job, load_xyz(self.water), self.water, OrcaSettings(0, 1, "HF", "STO-3G"))
        first = run_job(job, self.orca, timeout=60)
        with (job / first["artifacts"]["job.hess"]).open("a") as handle:
            handle.write("\n# changed artifact\n")
        repaired = run_job(job, self.orca, timeout=60)
        self.assertFalse(repaired["reused"])
        self.assertEqual(repaired["attempt"], "0002")
        self.assertEqual(repaired["vibrations"]["status"], "minimum")

    def test_workflow_skips_conformers_with_no_verified_minimum(self):
        atoms = load_xyz(self.water)
        cluster = {
            "schema_version": 1, "charge": 0, "multiplicity": 1, "bonds": [],
            "atoms": [{"element": a.element, "position_angstrom": a.position_angstrom} for a in atoms],
        }
        options = QmWorkflowOptions(
            method="HF", basis="STO-3G", native_preoptimization=False, esp=False, keep_conformers=1,
        )
        directory = self.root / "workflow"
        def rejected_first_job(job, *args, **kwargs):
            if job.parent.name == "0001":
                raise MinimumNotFound("first conformer has no verified minimum")
            return run_job(job, *args, **kwargs)

        with patch("uniprotff.qm_workflow.run_job", side_effect=rejected_first_job):
            result = run_qm_workflow(
                cluster, directory, self.orca, options=options, extra_conformers=[self.water], timeout=60,
            )
        self.assertEqual(result["lowest_energy_conformer"], "0002")
        self.assertEqual(result["rejected_conformers"][0]["id"], "0001")

    def test_frequency_recovers_from_converged_optimization(self):
        combined = self.root / "combined"
        settings = OrcaSettings(0, 1, "HF", "STO-3G", "opt-freq")
        prepare_job(combined, load_xyz(self.water), self.water, settings)
        with patch("uniprotff.orca._collect", side_effect=RuntimeError("interrupted before result collection")):
            with self.assertRaisesRegex(RuntimeError, "interrupted before result collection"):
                run_job(combined, self.orca, timeout=60)
        result = run_job(combined, self.orca, timeout=60)
        self.assertEqual(result["optimized_geometry_checkpoint"], "attempts/0001/job.xyz")
        self.assertEqual(result["attempt"], "0002")
        self.assertTrue(result["geometry_optimization_converged"])
        self.assertTrue((combined / result["artifacts"]["job.hess"]).is_file())


if __name__ == "__main__":
    unittest.main()
