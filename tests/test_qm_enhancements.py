import os
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import openmm as mm
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from uniprotff.cluster import build_cluster
from uniprotff.cluster_identity import cluster_binding
from uniprotff.cmap_workflow import CmapGeometryError, cmap_targets, match_cmap_surface
from uniprotff.conformer_screening import ani2x_off_domain
from uniprotff.electronic_state import advise_electronic_state
from uniprotff.fitting import fit_cluster
from uniprotff.fitting.common import HARTREE_TO_KCAL_MOL
from uniprotff.fitting.profiles import native_cmap_table
from uniprotff.orca import OrcaSettings, load_xyz, prepare_job, run_job
from uniprotff.quality import evaluate_mm_surface
from uniprotff.storage import read_json
from uniprotff.topology import assemble_capped_cluster_topology


DATA = Path(__file__).parent / "data"
ORCA = os.environ.get("UNIPROTFF_ORCA")


def _rotate_backbone(cluster: dict, torsions: Sequence, axis: Sequence[float]) -> list:
    editable = Chem.RWMol()
    conformer = Chem.Conformer(len(cluster["atoms"]))
    for index, atom in enumerate(cluster["atoms"]):
        editable.AddAtom(Chem.Atom(atom["element"]))
        conformer.SetAtomPosition(index, atom["position_angstrom"])
    types = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE}
    for bond in cluster["bonds"]:
        editable.AddBond(*bond["atoms"], types[bond["order"]])
    editable.AddConformer(conformer)
    Chem.SanitizeMol(editable)
    original = editable.GetConformer()
    frames = []
    for phi in axis:
        for psi in axis:
            pose = Chem.Conformer(original)
            rdMolTransforms.SetDihedralDeg(pose, *torsions[0], phi)
            rdMolTransforms.SetDihedralDeg(pose, *torsions[1], psi)
            frames.append(pose.GetPositions().tolist())
    return frames


class QuantumEnhancementTests(unittest.TestCase):
    def test_cmap_replaces_parent_at_matching_poses(self):
        cluster = build_cluster(DATA / "chemistry_ala_tripeptide.pdb", chain_name="A", seqid="2")
        targets = cluster["fit_targets"]["cmap"]
        self.assertEqual(cmap_targets(cluster, None)[0], 0)
        self.assertEqual(cmap_targets(cluster, 4)[1], targets)
        torsions = [targets[0]["phi"], targets[0]["psi"]]
        axis = [0.0, 90.0, 180.0, 270.0]
        angles = np.radians(axis)
        correction = 0.5 * np.sin(angles[:, None]) * np.cos(angles)
        raw_surface = {
            "torsions": torsions,
            "phi_degrees": axis,
            "psi_degrees": axis,
            "geometries_angstrom": _rotate_backbone(cluster, torsions, axis),
        }

        for family in ("ff19sb", "charmm36m"):
            with self.subTest(family=family):
                parent = assemble_capped_cluster_topology(cluster, forcefield=family)
                surface = match_cmap_surface(parent, raw_surface, cluster=cluster, platform_name="Reference")
                baseline = np.asarray(surface["mm_energies_kcal_mol"])
                expected = baseline + correction
                surface["qm_energies_hartree"] = ((expected - 20.0) / HARTREE_TO_KCAL_MOL).tolist()
                patch = fit_cluster(cluster, forcefield=family, cmap_paths=[surface])
                self.assertEqual(patch["diagnostics"]["quality"]["coverage"]["cmaps"]["fitted"], 1)
                fitted_cmap = patch["diagnostics"]["cmaps"][0]
                self.assertEqual(fitted_cmap["observed_grid_cells"], 16)
                self.assertLess(fitted_cmap["max_angle_error_degrees"], 1e-6)
                wrong_baseline = baseline.copy()
                wrong_baseline[0, 0] += 0.1
                with self.assertRaisesRegex(ValueError, "CMAP baseline checksum"):
                    fit_cluster(cluster, forcefield=family, cmap_paths=[{
                        **surface, "mm_energies_kcal_mol": wrong_baseline.tolist(),
                    }])
                tabulation = patch["diagnostics"]["cmaps"][0]["native_tabulation"]
                self.assertEqual(tabulation["source_points_per_axis"], 4)
                self.assertEqual(tabulation["runtime_points_per_axis"], 24)
                fitted = assemble_capped_cluster_topology(cluster, forcefield=family, parameters=patch)
                force = next(f for f in fitted.system.getForces() if isinstance(f, mm.CMAPTorsionForce))
                self.assertEqual(force.getMapParameters(0)[0], 24)
                actual = np.asarray(evaluate_mm_surface(
                    fitted, raw_surface, cluster=cluster, platform_name="Reference",
                )).reshape(expected.shape)
                np.testing.assert_allclose(actual - actual[0, 0], expected - expected[0, 0], atol=1e-6)

    def test_cmap_rejects_bond_change_even_when_grid_angles_are_valid(self):
        cluster = build_cluster(DATA / "chemistry_ala_tripeptide.pdb", chain_name="A", seqid="2")
        target = cluster["fit_targets"]["cmap"][0]
        torsions = [target["phi"], target["psi"]]
        axis = [0.0, 90.0, 180.0, 270.0]
        frames = _rotate_backbone(cluster, torsions, axis)
        carbonyl_oxygen = next(
            i for i, atom in enumerate(cluster["atoms"]) if atom["role"] == "core" and atom["name"] == "O"
        )
        frames[7][carbonyl_oxygen][0] += 4.0
        surface = {
            "torsions": torsions, "phi_degrees": axis, "psi_degrees": axis,
            "qm_energies_hartree": [[0.] * 4 for _ in range(4)],
            "mm_energies_kcal_mol": [[0.] * 4 for _ in range(4)],
            "geometries_angstrom": frames,
        }
        with self.assertRaises(CmapGeometryError) as exc:
            fit_cluster(cluster, forcefield="ff19sb", cmap_paths=[surface])
        invalid = exc.exception.report["uncovered_points"]
        self.assertEqual([(p["phi_degrees"], p["psi_degrees"]) for p in invalid], [(90.0, 270.0)])
        self.assertEqual(invalid[0]["issues"][0]["kind"], "covalent_bond_length_change")

    def test_cmap_import_and_matching_reject_shifted_grid_frames(self):
        cluster = build_cluster(DATA / "chemistry_ala_tripeptide.pdb", chain_name="A", seqid="2")
        target = cluster["fit_targets"]["cmap"][0]
        torsions = [target["phi"], target["psi"]]
        axis = [0.0, 90.0, 180.0, 270.0]
        frames = _rotate_backbone(cluster, torsions, axis)
        surface = {
            "torsions": torsions, "phi_degrees": axis, "psi_degrees": axis,
            "qm_energies_hartree": [[0.] * 4 for _ in range(4)],
            "mm_energies_kcal_mol": [[0.] * 4 for _ in range(4)],
            "geometries_angstrom": frames[4:] + frames[:4],
            "max_angle_error_degrees": 0.0,
        }
        with self.assertRaises(CmapGeometryError) as exc:
            fit_cluster(cluster, cmap_paths=[surface])
        result = exc.exception.report
        self.assertEqual(result["verified_points"], 0)
        self.assertAlmostEqual(result["max_angle_error_degrees"], 90.0)
        self.assertTrue(all(row["issues"][0]["axis"] == "phi" for row in result["uncovered_points"]))
        parent = assemble_capped_cluster_topology(cluster)
        with self.assertRaises(CmapGeometryError):
            match_cmap_surface(parent, surface, cluster=cluster, platform_name="Reference")

    def test_native_cmap_tabulation_preserves_twelve_point_periodic_function(self):
        grid = np.random.default_rng(72).normal(size=(12, 12))
        table, report = native_cmap_table(grid)
        np.testing.assert_allclose(table[::2, ::2], grid, atol=1e-12)
        self.assertEqual(report["status"], "accepted")
        self.assertLess(report["max_sampled_error_kcal_mol"], 1e-12)

    def test_nondivisor_cmap_tabulation_reports_interpolation_error(self):
        grid = 10 * np.random.default_rng(72).normal(size=(5, 5))
        _, report = native_cmap_table(grid)
        self.assertFalse(report["retains_all_source_knots"])
        self.assertEqual(report["status"], "out_of_tolerance")
        self.assertGreater(report["max_sampled_error_kcal_mol"], report["tolerance_kcal_mol"])
        cluster = build_cluster(DATA / "chemistry_ala_tripeptide.pdb", chain_name="A", seqid="2")
        target = cluster["fit_targets"]["cmap"][0]
        patch = {
            "schema_version": 1, "forcefield": "ff19sb", "water_model": "opc", "cluster_binding": cluster_binding(cluster),
            "cmaps": [{
                "torsions": [target["phi"], target["psi"]],
                "angles_degrees": list(range(0, 360, 72)), "grid_kcal_mol": grid.tolist(),
            }],
        }
        with self.assertRaisesRegex(ValueError, "Sampled interpolation error is"):
            assemble_capped_cluster_topology(cluster, forcefield="ff19sb", parameters=patch)

    def test_metal_same_charge_candidates_depend_on_oxidation_evidence(self):
        metal = {
            "element": "Fe", "model_atom_index": 1, "oxidation_state": 2,
            "oxidation_source": "deposited atom or CCD charge", "confidence": "moderate",
            "multiplicity_candidates": [5, 1, 3],
        }
        cluster = {
            "charge": 2, "multiplicity": 5, "electronic_state": {
                "electron_count": 84, "charge_source": "sum of template formal charges", "metals": [metal],
            },
        }
        report = advise_electronic_state(cluster)
        self.assertEqual(report["status"], "insufficient_evidence")
        self.assertEqual(report["site_hypotheses"][0]["nominal_d_electrons"], 6)
        self.assertEqual(report["same_charge_screen_multiplicities"], [1, 3, 5])
        metal["confidence"] = "low"
        self.assertFalse(advise_electronic_state(cluster)["same_charge_screen_multiplicities"])

    def test_mlip_skips_formal_charges_and_unsupported_elements(self):
        cluster = {"charge": 0, "multiplicity": 1, "atoms": [{"element": "C"}]}
        self.assertIsNone(ani2x_off_domain(cluster))
        cluster["atoms"][0]["formal_charge"] = 1
        self.assertIn("formal charges", ani2x_off_domain(cluster))
        cluster["atoms"][0] = {"element": "Se"}
        self.assertIn("element", ani2x_off_domain(cluster))

    @unittest.skipUnless(ORCA, "set UNIPROTFF_ORCA for the real electronic convergence test")
    def test_scf_nonconvergence_runs_distinct_attempt_with_same_method(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            xyz = root / "water.xyz"
            xyz.write_text("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
            job = root / "qm"
            settings = OrcaSettings(0, 1, method="HF", task="energy", scf_max_iterations=1)
            prepare_job(job, load_xyz(xyz), xyz, settings)
            original = (job / "job.inp").read_bytes()
            result = run_job(job, Path(ORCA), timeout=30)
            first = read_json(job / "attempts" / "0001" / "attempt.json")
            second = read_json(job / "attempts" / result["attempt"] / "attempt.json")
            self.assertEqual(first["failure_kind"], "scf_nonconvergence")
            self.assertEqual(second["scf_recovery"]["keyword"], "SlowConv")
            self.assertIn("HF def2-SVP", (job / result["artifacts"]["job.inp"]).read_text())
            self.assertEqual((job / "job.inp").read_bytes(), original)
            self.assertTrue(run_job(job, Path(ORCA), timeout=30)["reused"])
