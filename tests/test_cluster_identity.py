"""Regression tests for the fitted patch and prepared structure atom mappings."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.distance import cdist

from uniprotff.auto_parameterization import combine_clusters
from uniprotff.cli import main
from uniprotff.cluster import build_cluster
from uniprotff.cluster_identity import cluster_binding
from uniprotff.fitting import fit_cluster
from uniprotff.fitting.common import BOHR_TO_ANGSTROM
from uniprotff.parameters import find_parameters
from uniprotff.storage import read_json, write_json
from uniprotff.topology import assemble_capped_cluster_topology, assemble_topology, extract_reference_parameters


DATA = Path(__file__).parent / "data"
CATALOG = DATA.parents[1] / "parameters/catalog.json"


def _core_index(cluster, name):
    return next(index for index, atom in enumerate(cluster["atoms"]) if atom["role"] == "core" and atom["name"] == name)


def _swapped_cluster(cluster, first, second):
    # Preserve the same molecular graph while assigning two atoms new QM indices.
    reordered = deepcopy(cluster)
    order = list(range(len(cluster["atoms"])))
    order[first], order[second] = order[second], order[first]
    old_to_new = {old: new for new, old in enumerate(order)}
    reordered["atoms"] = [reordered["atoms"][index] for index in order]
    for index, atom in enumerate(reordered["atoms"]):
        atom["qm_index"] = index
        if (parent := atom.get("parent_qm_index")) is not None:
            atom["parent_qm_index"] = old_to_new[parent]
    for bond in reordered["bonds"]:
        bond["atoms"] = sorted(old_to_new[index] for index in bond["atoms"])
    return reordered, order


def _fit_charges(cluster, charges):
    positions = np.asarray([atom["position_angstrom"] for atom in cluster["atoms"]])
    rng = np.random.default_rng(195)
    samples = rng.normal(size=(256, 3))
    grid = 8 * samples / np.linalg.norm(samples, axis=1, keepdims=True)
    esp = {
        "elements": [atom["element"] for atom in cluster["atoms"]],
        "charge": cluster["charge"],
        "multiplicity": cluster["multiplicity"],
        "positions_angstrom": positions.tolist(),
        "grid_bohr": grid.tolist(),
        "potential_au": ((1 / cdist(grid, positions / BOHR_TO_ANGSTROM)) @ charges).tolist(),
    }
    return fit_cluster(cluster, esp_paths=[esp], reference={"resp_restraint": {"strength": 0}})


class ClusterIdentityTests(unittest.TestCase):
    def test_same_element_permutation_rejects_crossed_charge_patches(self):
        source = DATA / "chemistry_ala_tripeptide.pdb"
        cluster = build_cluster(source, chain_name="A", seqid="2")
        cluster["fit_targets"]["backbone_anchors"] = []
        alpha, beta = (_core_index(cluster, name) for name in ("CA", "CB"))
        target_charges = np.zeros(len(cluster["atoms"]))
        target_charges[[alpha, beta, _core_index(cluster, "N")]] = [0.0337, 0.5973, -0.631]
        patch = _fit_charges(cluster, target_charges)
        reordered, order = _swapped_cluster(cluster, alpha, beta)
        other_patch = _fit_charges(reordered, target_charges[order])
        self.assertAlmostEqual(patch["charges"][alpha]["charge_e"], 0.0337)
        self.assertAlmostEqual(other_patch["charges"][alpha]["charge_e"], 0.5973)

        for valid_cluster, valid_patch, alpha_index in ((cluster, patch, alpha), (reordered, other_patch, beta)):
            whole = assemble_topology(source, cluster=valid_cluster, parameters=valid_patch)
            capped = assemble_capped_cluster_topology(valid_cluster, parameters=valid_patch)
            self.assertAlmostEqual(whole.structure.atoms[whole.cluster_atoms[alpha_index]].charge, 0.0337)
            self.assertAlmostEqual(capped.structure.atoms[capped.cluster_atoms[alpha_index]].charge, 0.0337)
            self.assertAlmostEqual(whole.charge_e, 0.0)
        with self.assertRaisesRegex(ValueError, "ordered atom identities"):
            assemble_topology(source, cluster=cluster, parameters=other_patch)
        with self.assertRaisesRegex(ValueError, "ordered atom identities"):
            assemble_capped_cluster_topology(reordered, parameters=patch)

        patch.pop("cluster_binding")
        with self.assertRaisesRegex(ValueError, "lack a cluster binding"):
            assemble_topology(source, cluster=cluster, parameters=patch)

    def test_appended_template_cannot_expand_the_patch_scope(self):
        source = DATA / "chemistry_ala_ethanol.pdb"
        peptide = build_cluster(source, chain_name="A", seqid="2")
        ethanol = build_cluster(source, chain_name="B", seqid="10", smiles="CCO")
        combined = combine_clusters(peptide, ethanol)
        patch = {
            "schema_version": 1, "forcefield": "amber19sb", "cluster_binding": cluster_binding(peptide),
            "charges": [{"atom": len(peptide["atoms"]), "charge_e": 0.0}],
        }
        with self.assertRaisesRegex(ValueError, "zero-based indices"):
            assemble_topology(source, cluster=combined, parameters=patch)
        patch["charges"][0]["atom"] = _core_index(peptide, "CA")
        combined["bonds"].append({"atoms": [0, len(peptide["atoms"])], "kind": "covalent", "order": 1})
        with self.assertRaisesRegex(ValueError, "ordered atom identities"):
            assemble_topology(source, cluster=combined, parameters=patch)

    def test_repair_rebases_bound_patch_and_appends_catalog_template(self):
        source = DATA / "chemistry_ala_ethanol.pdb"
        parent_source = DATA / "chemistry_ala_tripeptide.pdb"
        parent_cluster = build_cluster(parent_source, chain_name="A", seqid="2")
        reference = extract_reference_parameters(assemble_topology(parent_source, cluster=parent_cluster), parent_cluster)
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            missing_atom_source = directory / "missing-A1-CB.pdb"
            missing_atom_source.write_text("".join(
                line for line in source.read_text().splitlines(keepends=True)
                if not (line[12:16].strip() == "CB" and line[22:26].strip() == "1")
            ))
            cluster = build_cluster(missing_atom_source, chain_name="A", seqid="2")
            nitrogen, alpha = (_core_index(cluster, name) for name in ("N", "CA"))
            self.assertEqual(cluster["atoms"][nitrogen]["source"]["model_atom_index"], 5)
            expected_charge = reference[_core_index(parent_cluster, "N")]["charge_e"] + 0.03
            parameters = {
                "schema_version": 1, "forcefield": "amber19sb", "cluster_binding": cluster_binding(cluster),
                "charges": [
                    {"atom": nitrogen, "charge_e": expected_charge},
                    {"atom": alpha, "charge_e": reference[_core_index(parent_cluster, "CA")]["charge_e"] - 0.03},
                ],
            }
            cluster_path, parameters_path = directory / "cluster.json", directory / "params.json"
            write_json(cluster_path, cluster)
            write_json(parameters_path, parameters)
            output = directory / "build"
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(list(map(str, [
                    "build", missing_atom_source, "--repair", "--auto-param", "--dry", "--format", "openmm",
                    "--cluster", cluster_path, "--params", parameters_path, "--catalog", CATALOG, "-o", output,
                ])))
            self.assertEqual(code, 0, f"{stdout.getvalue()}\n{stderr.getvalue()}")

            document = read_json(output / "exports/topology-ir.json")
            assembled_n = document["atoms"][document["cluster_atom_map"][str(nitrogen)]]
            self.assertEqual(assembled_n["source"]["atom"], "N")
            self.assertEqual(assembled_n["source"]["model_atom_index"], 5)
            self.assertAlmostEqual(assembled_n["charge_e"], expected_charge)
            self.assertAlmostEqual(document["total_charge_e"], 0.0)
            provenance = document["provenance"]
            self.assertEqual(provenance["fit"]["original_cluster_binding"], parameters["cluster_binding"])
            self.assertEqual(provenance["auto_parameterization"]["components"][0]["id"], "ethanol")
            preparation = read_json(output / provenance["structure_preparation"]["report"])
            recorded, = [row for row in preparation["observed_atom_mapping"]
                         if row["source"]["model_atom_index"] == 5]
            self.assertEqual(recorded["prepared"]["model_atom_index"], 6)
            self.assertEqual(read_json(parameters_path), parameters)

    def test_only_the_archived_legacy_pair_is_reusable(self):
        entry, = find_parameters(CATALOG, "ferrocene", "ff19sb")
        source, = entry.files("geometry")
        files = entry.build_files(source, 1)
        cluster, parameters = (read_json(files[role][0]) for role in ("cluster", "parameters"))
        ir = assemble_topology(source, cluster=cluster, parameters=parameters, template_files=files["template"])
        self.assertEqual(len(ir.cluster_atoms), len(cluster["atoms"]))
        changed, _ = _swapped_cluster(cluster, 1, 2)
        with self.assertRaisesRegex(ValueError, "lack a cluster binding"):
            assemble_topology(source, cluster=changed, parameters=parameters, template_files=files["template"])


if __name__ == "__main__":
    unittest.main()
