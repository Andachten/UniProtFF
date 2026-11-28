import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from uniprotff.cli import main


DATA = Path(__file__).parent / "data"


class CliTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def invoke(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(list(map(str, args)))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_structure_shortcut_uses_readable_analysis_and_json_round_trips(self):
        source = DATA / "chemistry_mse_tripeptide.pdb"
        path = self.directory / "analysis.json"
        code, text, failure = self.invoke(source)
        self.assertEqual((code, failure), (0, ""))
        self.assertIn("A:2:MSE", text)
        self.assertIn("noncanonical amino acid", text)
        code, output, failure = self.invoke("show", source, "-o", path, "--json")
        self.assertEqual((code, failure), (0, ""))
        self.assertEqual(json.loads(output), json.loads(path.read_text()))

    def test_build_reuses_the_typing_and_qc_workflow(self):
        output = self.directory / "dry"
        source = DATA / "chemistry_ala_tripeptide.pdb"
        code, text, failure = self.invoke("build", source, "--ff", "CHARMM36m", "--dry", "-o", output)
        self.assertEqual((code, failure), (0, ""))
        self.assertIn("CHARMM36m / CHARMM-modified TIP3P", text)
        self.assertIn("Quality      passed", text)
        self.assertTrue((output / "exports/system.top").is_file())
        code, legacy, failure = self.invoke("inspect", source)
        self.assertEqual((code, failure), (0, ""))
        self.assertEqual(json.loads(legacy)["residue_counts"], {"protein": 3})

    def test_periodic_box_error_explains_how_to_rebuild(self):
        from uniprotff.simulation import check_box

        coordinates = self.directory / "small.gro"
        coordinates.write_text("Small box\n0\n1.722 2.5 2.5\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "default solvated build.*--padding"):
            check_box(coordinates, 1.0)

    def test_simulate_rejects_changed_validated_exports(self):
        output = self.directory / "build"
        code, _, error = self.invoke(
            "build", DATA / "chemistry_ala_tripeptide.pdb", "--dry", "-o", output,
        )
        self.assertEqual(code, 0, error)
        with (output / "exports/system.top").open("a") as handle:
            handle.write("\n; changed after build\n")
        with patch("uniprotff.simulation.run_production") as launch:
            code, _, error = self.invoke("simulate", output, "--gmx", "/path/gmx")
        self.assertEqual(code, 1)
        self.assertIn("GROMACS files changed since export", error)
        launch.assert_not_called()

    def test_simulate_follows_the_latest_successful_export_directory(self):
        export_dir = self.directory / "validation-attempts/attempt-123/exports"
        export_dir.mkdir(parents=True)
        (self.directory / "simulation-report.json").write_text(json.dumps({
            "schema_version": 1, "passed": True,
            "exports": {
                "directory": str(export_dir.relative_to(self.directory)),
                "forcefield": "amber19sb",
                "artifacts": {"gromacs": {"topology": "system.top"}},
            },
        }))
        fake_report = {"elapsed_ns": 10.0, "steps": 5_000_000, "trajectory_frames": 1001}
        with patch("uniprotff.simulation.run_production", return_value=fake_report) as production:
            code, output, failure = self.invoke(
                "simulate", self.directory, "--gpu", 2, "--gmx", "/path/gmx", "--json",
            )
        self.assertEqual(code, 0, failure)
        self.assertEqual(json.loads(output)["elapsed_ns"], 10.0)
        self.assertEqual(production.call_args.args[:2], (export_dir, self.directory / "md"))
        self.assertEqual(production.call_args.kwargs["family"], "amber19sb")
        self.assertEqual(production.call_args.kwargs["gpu"], 2)


if __name__ == "__main__":
    unittest.main()
