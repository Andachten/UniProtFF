"""Regression tests for MD acceptance at public CLI entry points."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openmm import app, unit

from uniprotff.cli import main
from uniprotff.simulation import DT_PS, settings
from uniprotff.storage import artifact_digests, read_json, write_json


class ProductionAcceptanceTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.exports = self.root / "exports"
        self.run = self.root / "md"
        self.exports.mkdir()
        self.run.mkdir()

    def invoke(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            code = main([*map(str, args), "--json"])
        self.assertTrue(output.getvalue(), f"no JSON was written for exit code {code}")
        return code, json.loads(output.getvalue())

    def gromacs_archive(self):
        gmx_files = {"topology": "system.top", "parameters": "system.itp", "coordinates": "system.gro"}
        for name in (*gmx_files.values(), "topology-ir.json"):
            (self.exports / name).write_text(name)
        write_json(self.exports / "export-report.json", {
            "schema_version": 1, "forcefield": "amber19sb", "artifacts": {"gromacs": gmx_files},
            "artifact_sha256": artifact_digests(self.exports, (*gmx_files.values(), "topology-ir.json")),
        })
        write_json(self.run / "plan.json", {
            "schema_version": 1, "family": "ff19sb", "exports": "../exports", "target_production_ns": 0.01,
            "inputs_sha256": artifact_digests(self.exports, gmx_files.values()),
            "stages": settings("ff19sb", {"nvt": 50_000, "npt": 100_000, "prod": 5_000}, 2026),
        })
        for name in ("prod.cpt", "prod.xtc", "prod.edr", "prod.tpr", "prod.log"):
            (self.run / name).write_text("Finished mdrun\n" if name == "prod.log" else name)
        raw = artifact_digests(self.run, ["prod.cpt", "prod.xtc"])
        write_json(self.run / "verification.json", {
            "schema_version": 1, "trajectory_sha256": raw["prod.xtc"], "checkpoint_sha256": raw["prod.cpt"],
        })

    def test_gromacs_simulate_propagates_changed_map_after_physical_completion(self):
        self.gromacs_archive()
        (self.exports / "topology-ir.json").write_text("different mapping")
        duration = {
            "steps": 5000, "elapsed_ns": 0.01, "elapsed_ps": 10.0, "dt_ps": DT_PS, "first_time_ps": 0.0,
            "last_time_ps": 10.0, "trajectory_frames": 2, "box_frames": 2, "trajectory_atoms": 2,
        }
        (self.run / "thermo.xvg").write_text("0 -100 300 1 1000\n10 -99 301 1 1000\n")
        with (
            patch("uniprotff.simulation.gromacs_version", return_value="2026.4"),
            patch("uniprotff.simulation.checkpoint", return_value=(5000, 10.0)),
            patch("uniprotff.simulation.verify_production_tpr"),
            patch("uniprotff.simulation.production_report", return_value=duration),
            patch("uniprotff.simulation.run_phase") as integrate,
        ):
            code, result = self.invoke("simulate", self.exports, "--output-dir", self.run, "--ns", "0.01", "--gmx", "/gmx")
        integrate.assert_not_called()
        self.assertEqual(code, 2)
        self.assertFalse(result["passed"])
        self.assertEqual(result["execution"]["status"], "completed")
        self.assertEqual(result["evidence"]["export_inputs"]["changed_files"], ["topology-ir.json"])
        self.assertEqual(result["trajectory_qc"]["status"], "failed")
        for filename in ("trajectory-qc.json", "verification.json", "status.json"):
            stored = read_json(self.run / filename)
            self.assertEqual(stored["status"], "failed")
            self.assertEqual(stored["execution"]["elapsed_ns"], 0.01)
            self.assertEqual(stored["evidence"]["status"], "failed")

    def test_gromacs_recheck_blocks_a_copy_missing_run_files_and_exports(self):
        self.gromacs_archive()
        for name in ("prod.log", "prod.tpr"):
            (self.run / name).unlink()
        for name in ("system.gro", "topology-ir.json"):
            (self.exports / name).unlink()
        with (
            patch("uniprotff.simulation.gromacs_executable", return_value=Path("/gmx")),
            patch("uniprotff.simulation.gromacs_version", return_value="2026.4"),
            patch("uniprotff.simulation.checkpoint", return_value=(5000, 10)),
            patch("uniprotff.simulation.production_report") as verify,
        ):
            code, result = self.invoke("trajectory-qc", self.root)
        verify.assert_not_called()
        self.assertEqual(code, 2)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["execution"]["checkpoint_step"], 5000)
        self.assertEqual(result["evidence"]["production_artifacts"]["missing_files"], ["prod.log", "prod.tpr"])
        self.assertEqual(result["evidence"]["export_inputs"]["missing_files"], ["system.gro", "topology-ir.json"])

    def test_gromacs_simulate_preserves_the_absence_of_the_original_plan(self):
        self.gromacs_archive()
        (self.run / "plan.json").unlink()
        with (
            patch("uniprotff.simulation.gromacs_version", return_value="2026.4"),
            patch("uniprotff.simulation.run_phase") as integrate,
        ):
            code, result = self.invoke("simulate", self.exports, "--output-dir", self.run, "--ns", "0.01", "--gmx", "/gmx")
        self.assertEqual(code, 2)
        self.assertEqual(result["status"], "blocked")
        self.assertFalse((self.run / "plan.json").exists())
        integrate.assert_not_called()

    def openmm_archive(self):
        topology = app.Topology()
        residue = topology.addResidue("ARG", topology.addChain())
        topology.addAtom("C", app.element.carbon, residue)
        topology.setUnitCellDimensions(unit.Quantity([3, 3, 3], unit.nanometer))
        with (self.exports / "system.cif").open("w") as stream:
            app.PDBxFile.writeFile(topology, [[0, 0, 0]] * unit.nanometer, stream)
        (self.exports / "system.xml").write_text("archived system")
        write_json(self.exports / "topology-ir.json", {
            "schema_version": 1, "atoms": [{"index": 0}], "provenance": {},
        })
        files = ["system.cif", "system.xml", "topology-ir.json"]
        hashes = artifact_digests(self.exports, files)
        write_json(self.exports / "export-report.json", {
            "schema_version": 1, "artifacts": {"openmm": {"system": files[1], "coordinates_mmcif": files[0]}},
            "artifact_sha256": hashes,
        })
        write_json(self.run / "plan.json", {
            "schema_version": 1, "engine": "OpenMM", "steps": 5001, "requested_ns": 0.010002,
            "temperature_k": 300, "pressure_bar": 1, "artifact_sha256": hashes,
        })
        segment = self.run / "segment-0001"
        segment.mkdir()
        (self.run / "equilibrated.cpt").write_text("initial checkpoint")
        for name in ("checkpoint.cpt", "trajectory.dcd", "last-frame.dcd"):
            (segment / name).write_text(name)
        write_json(segment / "sampling.json", {
            "schema_version": 1, "frames": [
                {"step": step, "time_ps": step * DT_PS, "potential_kj_mol": -100,
                 "temperature_kelvin": 300, "volume_nm3": 27, "nearest_water_oxygen_nm": []}
                for step in (5000, 5001)
            ],
        })
        checkpoint = "segment-0001/checkpoint.cpt"
        trajectories = ["segment-0001/trajectory.dcd", "segment-0001/last-frame.dcd"]
        verified = ["equilibrated.cpt", checkpoint, *trajectories, "segment-0001/sampling.json"]
        write_json(self.run / "verification.json", {
            "schema_version": 1, "engine": "OpenMM", "passed": True, "steps": 5001, "checkpoint": checkpoint,
            "checkpoint_time_ps": 10.002, "artifact_sha256": artifact_digests(self.run, verified),
            "trajectories": trajectories, "trajectory_frames": 2,
        })

    def test_openmm_simulate_and_recheck_require_complete_legacy_inventory(self):
        self.openmm_archive()
        with patch("uniprotff.openmm_production._platform", side_effect=AssertionError("must not launch MD")):
            code, result = self.invoke("simulate", self.exports, "--output-dir", self.run, "--ns", "0.010002")
            self.assertEqual(code, 0)
            self.assertEqual(result["execution"]["status"], "completed")
            self.assertEqual(result["evidence"]["status"], "verified")
            self.assertEqual(result["trajectory_qc"]["status"], "passed")
            (self.run / "segment-0001/last-frame.dcd").unlink()
            for command in (("simulate", self.exports, "--output-dir", self.run, "--ns", "0.010002"),
                            ("trajectory-qc", self.root)):
                code, result = self.invoke(*command)
                self.assertEqual(code, 2)
                self.assertEqual(result["status"], "blocked")
                self.assertEqual(result["execution"]["checkpoint_step"], 5001)
                self.assertIn("segment-0001/last-frame.dcd", result["evidence"]["production_artifacts"]["missing_files"])

    def test_openmm_recheck_does_not_accept_an_omitted_segment_hash(self):
        self.openmm_archive()
        verification = self.run / "verification.json"
        record = read_json(verification)
        record["artifact_sha256"].pop("segment-0001/sampling.json")
        write_json(verification, record)
        code, result = self.invoke("trajectory-qc", self.root)
        self.assertEqual(code, 2)
        self.assertEqual(result["evidence"]["production_artifacts"]["unrecorded_files"], ["segment-0001/sampling.json"])
        self.assertEqual(result["execution"]["status"], "completed")

    def test_openmm_recheck_recomputes_qc_from_sampling_and_keeps_engine_when_receipt_is_missing(self):
        self.openmm_archive()
        path = self.run / "segment-0001/sampling.json"
        samples = read_json(path)
        samples["frames"][0]["temperature_kelvin"] = 400
        write_json(path, samples)
        verification = self.run / "verification.json"
        record = read_json(verification)
        record["artifact_sha256"].update(artifact_digests(self.run, ["segment-0001/sampling.json"]))
        write_json(verification, record)
        code, result = self.invoke("trajectory-qc", self.root)
        self.assertEqual(code, 2)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["evidence"]["status"], "verified")
        self.assertEqual(result["checks"]["thermodynamics"]["status"], "failed")
        verification.unlink()
        code, result = self.invoke("trajectory-qc", self.root)
        self.assertEqual(code, 2)
        self.assertEqual(result["engine"], "OpenMM")
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["execution"]["status"], "unverified")

    def test_openmm_simulate_preserves_the_absence_of_legacy_checkpoint_receipt(self):
        self.openmm_archive()
        (self.run / "verification.json").unlink()
        with patch("uniprotff.openmm_production._platform", side_effect=AssertionError("must not launch MD")):
            code, result = self.invoke("simulate", self.exports, "--output-dir", self.run, "--ns", "0.010002")
        self.assertEqual(code, 2)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["evidence"]["verification_record"]["status"], "incomplete")
        self.assertFalse((self.run / "verification.json").exists())
