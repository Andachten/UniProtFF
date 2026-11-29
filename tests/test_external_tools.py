import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from uniprotff.cli import main
from uniprotff.external_tools import TOOLS, config_file, read_tool_settings
from uniprotff.simulation import gromacs_executable


class ExternalToolTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name).resolve()
        self.workspace = self.base / "project"
        self.workspace.mkdir()
        env = patch.dict(os.environ, {"UNIPROTFF_ROOT": str(self.workspace)})
        env.start()
        self.addCleanup(env.stop)
        for tool in TOOLS.values():
            os.environ.pop(tool.env, None)
        self.gmx = self.executable(self.workspace / "tools with spaces" / "gmx")
        probe = patch("uniprotff.simulation.gromacs_version", return_value="GROMACS version: 2026.4\n")
        self.version_probe = probe.start()
        self.addCleanup(probe.stop)

    def executable(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test executable")
        path.chmod(0o755)
        return path

    def invoke(self, *args):
        output, error = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
            code = main(list(map(str, args)))
        return code, output.getvalue(), error.getvalue()

    def test_saved_settings_follow_the_workspace_and_keep_existing_overrides(self):
        code, _, error = self.invoke("config", "set", "gromacs", self.gmx)
        self.assertEqual((code, error), (0, ""))
        self.assertEqual(read_tool_settings()["gromacs"], str(Path("tools with spaces/gmx")))
        self.assertEqual(gromacs_executable(), self.gmx)
        with patch.dict(os.environ, {"UNIPROTFF_GMX": str(self.executable(self.base / "env-gmx"))}):
            self.assertEqual(gromacs_executable(), self.base / "env-gmx")
            self.assertEqual(gromacs_executable(self.gmx), self.gmx)
            code, output, error = self.invoke("config", "show", "--json")
            self.assertEqual((code, error), (0, ""))
            self.assertEqual(json.loads(output)["tools"]["gromacs"]["source"], "environment")
        relocated = self.base / "relocated project"
        shutil.copytree(self.workspace, relocated)
        with patch.dict(os.environ, {"UNIPROTFF_ROOT": str(relocated)}):
            self.assertEqual(gromacs_executable(), relocated / "tools with spaces/gmx")

    def test_wrong_version_does_not_replace_existing_setting(self):
        self.assertEqual(self.invoke("config", "set", "gromacs", self.gmx)[0], 0)
        before = config_file().read_bytes()
        other = self.executable(self.base / "gmx-new")
        self.version_probe.side_effect = ValueError("expected GROMACS 2026.4")
        code, _, error = self.invoke("config", "set", "gromacs", other)
        self.assertEqual(code, 1)
        self.assertIn("expected GROMACS 2026.4", error)
        self.assertEqual(config_file().read_bytes(), before)
        self.assertEqual(self.invoke("config", "unset", "gromacs")[0], 0)
        self.assertEqual(read_tool_settings(), {})

    def test_wizard_retries_a_bad_path_and_saves_the_valid_path(self):
        answers = [str(self.base / "missing-gmx"), str(self.gmx)] + [""] * (len(TOOLS) - 1)
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", side_effect=answers):
            code, output, error = self.invoke("config")
        self.assertEqual(code, 0)
        self.assertIn("Paths are checked before saving.", output)
        self.assertIn("executable missing", error)
        self.assertEqual(gromacs_executable(), self.gmx)

    def test_noninteractive_config_reports_without_creating_files(self):
        with patch("sys.stdin.isatty", return_value=False), patch("builtins.input") as prompt:
            code, output, error = self.invoke("config")
        self.assertEqual((code, error), (0, ""))
        self.assertIn(str(config_file()), output)
        prompt.assert_not_called()
        self.assertFalse(config_file().exists())


if __name__ == "__main__":
    unittest.main()
