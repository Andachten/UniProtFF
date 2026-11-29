"""Reject ESP observations whose ordered chemical identity cannot be established."""

from __future__ import annotations

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from uniprotff.cluster_identity import cluster_binding
from uniprotff.fitting import fit_cluster
from uniprotff.qm_identity import cluster_atoms, esp_identity, qm_atom_map
from uniprotff.storage import digest_file, write_json


def _water():
    return {
        "schema_version": 1,
        "atoms": [
            {"element": "O", "position_angstrom": [0., 0., 0.], "name": "O", "role": "core"},
            {"element": "H", "position_angstrom": [0.96, 0., 0.], "name": "H1", "role": "core"},
            {"element": "H", "position_angstrom": [-0.24, 0.93, 0.], "name": "H2", "role": "core"},
        ],
        "bonds": [{"atoms": [0, i], "kind": "covalent", "order": 1} for i in (1, 2)],
        "charge": 0, "multiplicity": 1,
    }


def _observations(cluster):
    positions = [atom["position_angstrom"] for atom in cluster["atoms"]]
    return {
        "schema_version": 1,
        **esp_identity(["O", "H", "H"], positions, 0, 1),
        "cluster_binding": cluster_binding(cluster),
        "grid_bohr": [[0., 0., 6.], [0., 6., 2.], [6., 2., 0.], [-6., 0., 0.]],
        "potential_au": [-0.005, 0.006, 0.009, 0.004],
    }


class EspObservationIdentityTests(unittest.TestCase):
    def test_esp_must_match_elements_electronic_state_and_atom_order(self):
        cluster = _water()
        esp = _observations(cluster)
        result = fit_cluster(cluster, esp_paths=[esp])
        self.assertEqual(result["diagnostics"]["electrostatics"]["datasets"][0]["identity"], "ordered cluster")
        different_element = deepcopy(cluster)
        different_element["atoms"][0]["element"] = "S"
        with self.assertRaisesRegex(ValueError, "element order"):
            fit_cluster(different_element, esp_paths=[esp])
        with self.assertRaisesRegex(ValueError, "charge or multiplicity"):
            fit_cluster({**cluster, "charge": 1, "multiplicity": 2}, esp_paths=[esp])
        swapped = deepcopy(cluster)
        swapped["atoms"][1], swapped["atoms"][2] = swapped["atoms"][2], swapped["atoms"][1]
        with self.assertRaisesRegex(ValueError, "ordered cluster binding"):
            fit_cluster(swapped, esp_paths=[esp])
        moved = deepcopy(esp)
        moved["positions_angstrom"][1][0] += 0.01
        with self.assertRaisesRegex(ValueError, "conformer checksum"):
            fit_cluster(cluster, esp_paths=[moved])

    def test_unbound_external_esp_requires_ordered_reference_geometry(self):
        cluster = _water()
        esp = _observations(cluster)
        esp.pop("cluster_binding")
        esp.pop("conformer_sha256")
        ok = fit_cluster(cluster, esp_paths=[esp])["diagnostics"]["electrostatics"]["datasets"][0]
        self.assertEqual(ok["identity"], "ordered reference geometry")
        esp["positions_angstrom"][1][0] += 0.01
        with self.assertRaisesRegex(ValueError, "must match its reference geometry"):
            fit_cluster(cluster, esp_paths=[esp])
        esp.pop("elements")
        with self.assertRaisesRegex(ValueError, "needs ordered elements"):
            fit_cluster(cluster, esp_paths=[esp])

    def test_legacy_esp_requires_the_hashed_original_archive(self):
        cluster = _water()
        esp = _observations(cluster)
        for field in ("elements", "charge", "multiplicity", "cluster_binding", "conformer_sha256"):
            esp.pop(field)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "cluster.json"
            write_json(source, cluster)
            job = root / "conformers" / "0001" / "esp"
            artifact = job / "attempts" / "0001" / "esp.json"
            artifact.parent.mkdir(parents=True)
            write_json(artifact, esp)
            manifest = job / "job.json"
            write_json(job / "atom-map.json", {"schema_version": 1, "atoms": qm_atom_map(cluster_atoms(cluster))})
            (job / "job.inp").write_text("archived ESP input")
            write_json(manifest, {
                "schema_version": 1, "source": f"/archived-run/{source.name}", "source_sha256": digest_file(source),
                "elements": ["O", "H", "H"], "settings": {"task": "esp", "charge": 0, "multiplicity": 1},
                "sha256": {name: digest_file(job / name) for name in ("atom-map.json", "job.inp")},
            })
            relative = str(artifact.relative_to(job))
            write_json(job / "result.json", {
                "schema_version": 1, "job_sha256": digest_file(manifest),
                "artifacts": {"esp.json": relative}, "artifact_sha256": {relative: digest_file(artifact)},
            })
            result = fit_cluster(cluster, esp_paths=[artifact])
            info = result["diagnostics"]["electrostatics"]["datasets"][0]
            self.assertEqual(info["identity_source"], "verified legacy ORCA archive")
            stray = root / "esp.json"
            write_json(stray, esp)
            with self.assertRaisesRegex(ValueError, "lacks verifiable"):
                fit_cluster(cluster, esp_paths=[stray])
            write_json(artifact, {**esp, "potential_au": [0.] * 4})
            with self.assertRaisesRegex(ValueError, "recorded input changed"):
                fit_cluster(cluster, esp_paths=[artifact])
