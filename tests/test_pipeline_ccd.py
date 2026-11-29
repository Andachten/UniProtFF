"""Pipeline acceptance tracks the dictionary used to resolve structure chemistry."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from uniprotff.pipeline import run_pipeline
from uniprotff.storage import fingerprint, read_json, write_json


class PipelineCcdTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name).resolve()
        (root / "input.pdb").write_text("END\n")
        self.config = root / "settings.toml"
        self.config.write_text('source = "input.pdb"\n[selection]\nchain_name = "A"\nseqid = 1\n')
        self.out = root / "pipeline"
        self.ccd = root / "dictionary"
        self.ccd.mkdir()
        (self.ccd / "a").mkdir()
        self.component = self.ccd / "a" / "ALA.cif"
        self.component.write_text("data_ALA\n")

        environment = patch.dict(os.environ, {"UNIPROTFF_CCD": str(self.ccd)})
        environment.start()
        self.addCleanup(environment.stop)
        self.software = {"version": "test"}
        resolver = patch("uniprotff.pipeline.resolve_orca", return_value=Mock(
            software=Mock(return_value=self.software),
        ))
        resolver.start()
        self.addCleanup(resolver.stop)
        for name, value in (("_implementation_sha256", "test"), ("_pipeline_digests", {})):
            replacement = patch(f"uniprotff.pipeline.{name}", return_value=value)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.analyze = patch("uniprotff.pipeline.analyze_structure", side_effect=RuntimeError("analysis reached"))
        self.analyze_call = self.analyze.start()
        self.addCleanup(self.analyze.stop)

    def _completed(self):
        with self.assertRaisesRegex(RuntimeError, "analysis reached"):
            run_pipeline(self.config, self.out, executable=None)
        self.assertEqual(self.analyze_call.call_args.kwargs["ccd_path"], self.ccd)
        plan = read_json(self.out / "pipeline-plan.json")
        self.assertEqual(plan["ccd"]["path"], str(self.ccd))
        self.assertIn("a/ALA.cif", plan["ccd"]["sha256"])
        report = {
            "schema_version": 1, "passed": True, "implementation_sha256": "test",
            "artifact_sha256": {}, "orca_software": self.software,
            "input_plan_sha256": fingerprint({key: value for key, value in plan.items() if key != "orca_software"}),
        }
        write_json(self.out / "pipeline-report.json", report)
        self.analyze_call.reset_mock()
        return plan

    def test_reuse_and_same_path_content_change(self):
        plan = self._completed()
        self.assertTrue(run_pipeline(self.config, self.out, executable=None)["reused"])
        self.component.write_text("data_ALTERED\n")
        with self.assertRaisesRegex(ValueError, "CCD source or content changed"):
            run_pipeline(self.config, self.out, executable=None)
        self.analyze_call.assert_not_called()
        self.assertEqual(read_json(self.out / "pipeline-plan.json"), plan)

    def test_different_implicit_dictionary_path(self):
        self._completed()
        different = self.ccd.parent / "replacement.cif"
        different.write_text("not a dictionary\n")
        with patch.dict(os.environ, {"UNIPROTFF_CCD": str(different)}):
            with self.assertRaisesRegex(ValueError, "CCD source or content changed"):
                run_pipeline(self.config, self.out, executable=None)
        self.analyze_call.assert_not_called()

    def test_legacy_report_cannot_bypass_current_analysis(self):
        plan = self._completed()
        plan.pop("ccd")
        write_json(self.out / "pipeline-plan.json", plan)
        with self.assertRaisesRegex(RuntimeError, "analysis reached"):
            run_pipeline(self.config, self.out, executable=None)
        self.assertEqual(read_json(self.out / "pipeline-plan.json"), plan)
