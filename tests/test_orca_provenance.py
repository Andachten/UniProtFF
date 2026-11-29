"""Regression coverage for software identity at each ORCA cache boundary."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from uniprotff.orca import OrcaSettings, load_xyz, prepare_job, resolve_orca, run_job
from uniprotff.pipeline import run_pipeline
from uniprotff.qm_workflow import QmWorkflowOptions, run_qm_workflow
from uniprotff.slurm import SlurmOptions, SlurmPending
from uniprotff.storage import artifact_digests, digest_file, fingerprint, read_json, write_json


@unittest.skipUnless(os.name == "posix", "executable fixtures use POSIX shell scripts")
class OrcaProvenanceTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.water = self.root / "water.xyz"
        self.water.write_text("3\nwater\nO 0 0 0\nH 0.958 0 0\nH -0.24 0.928 0\n")
        installation = self.root / "original ORCA"
        installation.mkdir()
        self.binary = installation / "orca"
        self.binary.write_text("#!/bin/sh\nprintf '%s\\n' 'Program Version 6.1.1'\n")
        self.binary.chmod(0o755)
        for name in ("orca_2json", "orca_vpot"):
            companion = installation / name
            companion.write_text("#!/bin/sh\nexit 0\n")
            companion.chmod(0o755)

    def _prepare_energy(self):
        job = self.root / "energy"
        prepare_job(job, load_xyz(self.water), self.water, OrcaSettings(0, 1, "HF", "STO-3G", "energy"))
        return job

    @staticmethod
    def _collect_energy(job, attempt, *_):
        generated = ("job.gbw", "job.property.json", "final.xyz")
        for name in generated:
            (attempt / name).write_text("fixture\n")
        artifacts = {
            name: str((attempt / name).relative_to(job))
            for name in ("job.inp", "job.out", *generated)
        }
        return {
            "schema_version": 1,
            "orca_version": "6.1.1",
            "attempt": attempt.name,
            "energy_hartree": -75.0,
            "artifacts": artifacts,
            "artifact_sha256": artifact_digests(job, artifacts.values()),
        }

    @staticmethod
    def _change(path):
        with path.open("a") as stream:
            stream.write("# different build with the same version\n")

    def test_standalone_cache_uses_content_and_validates_executables(self):
        job = self._prepare_energy()
        moved = shutil.copytree(self.binary.parent, self.root / "moved ORCA") / "orca"
        with patch("uniprotff.orca._collect", side_effect=self._collect_energy):
            first = run_job(job, self.binary)
            self.assertEqual(first["orca_software"], {"version": "6.1.1", "sha256": {
                "orca": digest_file(self.binary), "orca_2json": digest_file(self.binary.with_name("orca_2json")),
            }})
            reused = run_job(job, moved)
            self.assertTrue(reused["reused"])
            self.assertEqual(reused["orca_executable"], str(self.binary))
            with self.assertRaisesRegex(ValueError, "executable missing"):
                run_job(job, self.root / "missing")
            with self.assertRaisesRegex(ValueError, "companion executable missing"):
                moved.with_name("orca_2json").chmod(0o644)
                run_job(job, moved)
            moved.with_name("orca_2json").chmod(0o755)
            for attempt_number, changed in ((2, moved.with_name("orca_2json")), (3, moved)):
                self._change(changed)
                recomputed = run_job(job, moved)
                self.assertFalse(recomputed["reused"])
                self.assertEqual(recomputed["attempt"], f"{attempt_number:04d}")
                self.assertEqual(recomputed["orca_software"]["sha256"][changed.name], digest_file(changed))

    def test_historical_completed_job_is_recomputed_and_archived(self):
        job = self._prepare_energy()
        path = job / "result.json"
        with patch("uniprotff.orca._collect", side_effect=self._collect_energy):
            first = run_job(job, self.binary)
            historical = read_json(path)
            historical.pop("orca_software")
            historical.pop("artifact_sha256")
            write_json(path, historical)
            recomputed = run_job(job, self.binary)
        self.assertFalse(recomputed["reused"])
        self.assertEqual(recomputed["attempt"], "0002")
        self.assertEqual(read_json(job / "legacy-result.json"), {
            **historical, "orca_software_status": "unverified_legacy",
        })
        self.assertTrue((job / first["artifacts"]["job.out"]).is_file())

    def test_slurm_rejects_unverified_or_changed_submissions_before_reattaching(self):
        job = self._prepare_energy()
        options = SlurmOptions(poll_seconds=0.001)
        with patch("uniprotff.slurm._scheduler") as scheduler:
            scheduler.side_effect = lambda argv: subprocess.CompletedProcess(
                argv, 0, "2861\n" if argv[0] == "sbatch" else "RUNNING\n", "",
            )
            with self.assertRaises(SlurmPending):
                run_job(job, self.binary, timeout=0.001, slurm=options)
            attempt = job / "attempts" / "0001"
            path = attempt / "attempt.json"
            submitted = read_json(path)
            historical = dict(submitted)
            historical.pop("orca_software")
            write_json(path, historical)
            with self.assertRaisesRegex(SlurmPending, "historical Slurm submission"):
                run_job(job, self.binary, slurm=options)
            self.assertEqual(read_json(path), historical)
            write_json(path, submitted)
            self._change(self.binary)
            with self.assertRaisesRegex(SlurmPending, "submitted ORCA software"):
                run_job(job, self.binary, slurm=options)
            self.assertEqual(read_json(path), submitted)
            submissions = [call for call in scheduler.call_args_list if call.args[0][0] == "sbatch"]
        self.assertEqual(len(submissions), 1)
        queued = subprocess.run(["sh", "slurm.sh"], cwd=attempt, check=False, timeout=5)
        self.assertNotEqual(queued.returncode, 0)
        self.assertIn("differs from the submitted SHA-256", (attempt / "job.out").read_text())
        self.assertFalse((job / "result.json").is_file())

    def test_qm_plan_pins_esp_converter(self):
        cluster = {
            "schema_version": 1, "charge": 0, "multiplicity": 1, "bonds": [],
            "atoms": [
                {"element": atom.element, "position_angstrom": atom.position_angstrom}
                for atom in load_xyz(self.water)
            ],
        }
        directory = self.root / "qm"
        options = QmWorkflowOptions(native_preoptimization=False)
        with patch("uniprotff.qm_workflow.run_job", side_effect=RuntimeError("stop before calculation")):
            with self.assertRaisesRegex(RuntimeError, "stop before calculation"):
                run_qm_workflow(cluster, directory, self.binary, options=options)
        converter = self.binary.with_name("orca_vpot")
        plan_path = directory / "qm-plan.json"
        plan = read_json(plan_path)
        self.assertEqual(plan["orca_software"]["sha256"]["orca_vpot"], digest_file(converter))
        self._change(converter)
        with self.assertRaisesRegex(ValueError, "different ORCA build"):
            run_qm_workflow(cluster, directory, self.binary, options=options)
        self.assertEqual(read_json(plan_path), plan)

    def test_pipeline_cache_requires_matching_orca_evidence(self):
        source = self.root / "source.pdb"
        source.write_text("source for cache validation\n")
        config = self.root / "settings.toml"
        config.write_text('source = "source.pdb"\n[selection]\nchain_name = "A"\nseqid = 1\n[quantum]\nesp = false\n')
        directory = self.root / "pipeline"
        directory.mkdir()
        plan_path = directory / "pipeline-plan.json"
        report_path = directory / "pipeline-report.json"
        plan = {
            "schema_version": 1,
            "config_sha256": digest_file(config),
            "input_sha256": {str(source): digest_file(source)},
            "ccd": {"path": None, "kind": "embedded_and_builtin", "sha256": {}},
        }
        report = {
            "schema_version": 1, "passed": True, "implementation_sha256": "test", "artifact_sha256": {},
            "input_plan_sha256": fingerprint(plan),
        }
        software = resolve_orca(self.binary).software()
        with (
            patch("uniprotff.pipeline.effective_ccd_path", return_value=None),
            patch("uniprotff.pipeline._implementation_sha256", return_value="test"),
            patch("uniprotff.pipeline._pipeline_digests", return_value={}),
            patch("uniprotff.pipeline.analyze_structure", side_effect=RuntimeError("recalculating pipeline")),
        ):
            write_json(plan_path, plan)
            write_json(report_path, report)
            with self.assertRaisesRegex(RuntimeError, "recalculating pipeline"):
                run_pipeline(config, directory, executable=self.binary)
            self.assertEqual(read_json(plan_path), plan)
            write_json(plan_path, {**plan, "orca_software": software})
            write_json(report_path, {**report, "orca_software": software})
            self.assertTrue(run_pipeline(config, directory, executable=self.binary)["reused"])
            with self.assertRaisesRegex(ValueError, "executable missing"):
                run_pipeline(config, directory, executable=self.root / "missing")
            self._change(self.binary.with_name("orca_2json"))
            with self.assertRaisesRegex(ValueError, "different ORCA build"):
                run_pipeline(config, directory, executable=self.binary)
