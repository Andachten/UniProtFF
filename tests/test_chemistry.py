import json
import tempfile
import unittest
from math import sqrt
from pathlib import Path

import gemmi
from rdkit import Chem
from rdkit.Chem import AllChem

from uniprotff.chemistry import analyze_structure
from uniprotff.cluster import build_cluster


DATA = Path(__file__).parent / "data"
MSE = DATA / "chemistry_mse_tripeptide.pdb"
ETHANOL = DATA / "chemistry_ala_ethanol.pdb"


def atom_row(serial, atom, residue, chain, number, element, xyz):
    x, y, z = xyz
    return (f"HETATM{serial:5d} {atom:^4} {residue:>3} {chain}{number:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}          {element:>2}")


def assert_map(test, cluster):
    inverse = cluster["atom_map"]["source_to_qm"]
    seen = set()
    for index, (atom, source) in enumerate(zip(cluster["atoms"], cluster["atom_map"]["qm_to_source"])):
        test.assertEqual(atom["qm_index"], index)
        if source is not None:
            test.assertEqual(atom["source"]["model_atom_index"], source)
            test.assertEqual(inverse[str(source)], index)
            test.assertNotIn(source, seen)
            seen.add(source)
        else:
            test.assertIsNotNone(atom["parent_qm_index"])
    json.dumps(cluster, allow_nan=False)


class ChemistryTests(unittest.TestCase):
    def test_modified_tripeptide_has_realized_caps_and_backbone_map(self):
        detected = analyze_structure(MSE)
        self.assertEqual(detected["residue_counts"], {"protein": 2, "modified_amino_acid": 1})
        self.assertEqual(detected["residues"][1]["parent"], "MET")
        self.assertEqual(detected["residues"][1]["modification"], "noncanonical_amino_acid")
        cluster = build_cluster(MSE, chain_name="A", seqid="2")
        self.assertEqual((cluster["charge"], cluster["multiplicity"]), (0, 1))
        self.assertEqual([group["type"] for group in cluster["cap_groups"]], ["ACE", "NME"])
        self.assertEqual(set(cluster["backbone_dihedrals"]), {"phi", "psi"})
        self.assertEqual(len(cluster["fit_targets"]["backbone_anchors"]), 4)
        self.assertTrue(any(atom["element"] == "Se" for atom in cluster["atoms"]))
        self.assertTrue(any(atom["source"] is None and atom["element"] == "H" for atom in cluster["atoms"]))
        assert_map(self, cluster)

    def test_ligand_smiles_completion_and_partner_residue_separation(self):
        report = analyze_structure(ETHANOL)
        self.assertEqual(report["residue_counts"], {"protein": 3, "ligand": 1})
        cluster = build_cluster(ETHANOL, chain_name="B", seqid="10", smiles="CCO")
        self.assertEqual(len(cluster["atoms"]), 9)
        self.assertEqual(len(cluster["bonds"]), 8)
        self.assertEqual([atom["element"] for atom in cluster["atoms"][:3]], ["C", "C", "O"])
        self.assertEqual({atom["role"] for atom in cluster["atoms"]}, {"core"})
        self.assertEqual({atom["residue"]["chain"] for atom in cluster["atoms"]}, {"B"})
        assert_map(self, cluster)

    def test_mmcif_embedded_bond_orders_are_used(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "acetaldehyde.cif"
            pdb = Path(directory) / "acetaldehyde.pdb"
            rows = [
                atom_row(1, "C1", "ALD", "A", 1, "C", (0.0, 0.0, 0.0)),
                atom_row(2, "C2", "ALD", "A", 1, "C", (1.50, 0.0, 0.0)),
                atom_row(3, "O1", "ALD", "A", 1, "O", (2.12, 1.05, 0.0)),
            ]
            pdb.write_text("\n".join([*rows, "END", ""]))
            document = gemmi.read_structure(str(pdb)).make_mmcif_document()
            block = document.sole_block()
            atoms = block.init_loop("_chem_comp_atom.", ["comp_id", "atom_id", "type_symbol", "charge"])
            for atom, element in [("C1", "C"), ("C2", "C"), ("OX", "O")]:
                atoms.add_row(["ALD", atom, element, "0"])
            bonds = block.init_loop("_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2", "value_order"])
            bonds.add_row(["ALD", "C1", "C2", "SING"])
            bonds.add_row(["ALD", "C2", "OX", "DOUB"])
            document.write_file(str(path))
            cluster = build_cluster(path, chain_name="A", seqid="1")
        self.assertEqual(len(cluster["atoms"]), 7)
        self.assertEqual([bond["order"] for bond in cluster["bonds"] if bond["atoms"] == [1, 2]], [2.0])
        assert_map(self, cluster)

    def test_crosschain_disulfide_caps_the_partner_sidechain(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "disulfide.pdb"
            origin = [
                ("N", "N", (-1.45, 0.00, 0.00)), ("CA", "C", (0.00, 0.00, 0.00)),
                ("C", "C", (0.30, 1.49, 0.00)), ("O", "O", (1.43, 1.94, 0.00)),
                ("CB", "C", (0.00, -0.25, 1.51)), ("SG", "S", (0.00, -0.25, 3.32)),
            ]
            rows = []
            for chain in ("A", "B"):
                for atom, element, (x, y, z) in origin:
                    coordinate = (x, y, z if chain == "A" else 8.68 - z)
                    rows.append(atom_row(len(rows) + 1, atom, "CYS", chain, 1, element, coordinate))
            path.write_text("\n".join([*rows, "END", ""]))
            report = analyze_structure(path)
            cluster = build_cluster(path, chain_name="A", seqid="1")
        self.assertTrue(any(link["source"] == "disulfide distance screen" for link in report["connections"]))
        self.assertEqual([group["type"] for group in cluster["cap_groups"]], ["link_hydrogen"])
        environment = [atom for atom in cluster["atoms"] if atom["role"] == "environment"]
        self.assertEqual({atom["name"] for atom in environment if atom["source"] is not None}, {"CB", "SG"})
        self.assertEqual(cluster["charge"], 0)
        self.assertTrue(any(
            all(cluster["atoms"][idx]["element"] == "S" for idx in bond["atoms"])
            for bond in cluster["bonds"]
        ))
        assert_map(self, cluster)

    def test_first_shell_geometry_and_redox_override(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "zinc.pdb"
            rows = [atom_row(1, "ZN", "ZN", "M", 1, "ZN", (0.0, 0.0, 0.0))]
            for offset, direction in enumerate(((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)), start=1):
                coordinates = tuple(2.1 * axis / sqrt(3.0) for axis in direction)
                rows.append(atom_row(offset + 1, "O", "HOH", "W", offset, "O", coordinates))
            path.write_text("\n".join([*rows, "END", ""]))
            report = analyze_structure(path)
            cluster = build_cluster(path, chain_name="M", seqid="1")
            overridden = build_cluster(path, chain_name="M", seqid="1",
                                       overrides={"oxidation_states": {"1": 1}}, multiplicity=2)
        self.assertEqual(report["metals"][0]["geometry"], "tetrahedral")
        self.assertEqual(len(report["metals"][0]["donors"]), 4)
        self.assertEqual((cluster["charge"], cluster["multiplicity"]), (2, 1))
        self.assertEqual(sum(bond["kind"] == "coordination" for bond in cluster["bonds"]), 4)
        self.assertEqual(len(cluster["atoms"]), 13)
        self.assertEqual((overridden["charge"], overridden["multiplicity"]), (1, 2))
        self.assertEqual(overridden["electronic_state"]["metals"][0]["oxidation_source"], "user oxidation-state override")
        assert_map(self, cluster)

    def test_histidine_variant_override_changes_charge_and_valence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "histidine.pdb"
            molecule = Chem.AddHs(Chem.MolFromSequence("AHA"), addResidueInfo=True)
            self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=91), 0)
            path.write_text(Chem.MolToPDBBlock(Chem.RemoveHs(molecule), flavor=2))
            neutral = build_cluster(path, chain_name="A", seqid="2", overrides={"protonation": {"A:2:HIS": "HID"}})
            cation = build_cluster(path, chain_name="A", seqid="2", overrides={"protonation": {"A:2:HIS": "HIP"}})
        self.assertEqual((neutral["charge"], cation["charge"]), (0, 1))
        self.assertEqual(len(cation["atoms"]) - len(neutral["atoms"]), 1)
        assert_map(self, neutral)
        assert_map(self, cation)

    def test_smiles_radical_keeps_its_hydrogen_count_and_doublet(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "methyl.pdb"
            path.write_text(atom_row(1, "C", "QXZ", "A", 1, "C", (0, 0, 0)) + "\nEND\n")
            cluster = build_cluster(path, chain_name="A", seqid="1", smiles="[CH3]")
        self.assertEqual(len(cluster["atoms"]), 4)
        self.assertEqual(cluster["electronic_state"]["ligand_radical_electrons"], 1)
        self.assertEqual(cluster["multiplicity"], 2)


if __name__ == "__main__":
    unittest.main()
