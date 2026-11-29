from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gemmi
import numpy as np

from uniprotff.gap_repair.stereochemistry import check_stereochemistry, orient_alpha_sidechain, signed_volume
from uniprotff.gap_repair.structures import BACKBONE, Deposition, Slot


def source_cif(path, *, protection=False, multi=False):
    doc = gemmi.cif.Document()
    block = doc.add_new_block("experimental")
    block.set_mmcif_category("_entity_poly.", {"entity_id": ["1"], "type": ["polypeptide(L)"]})
    block.set_mmcif_category("_pdbx_poly_seq_scheme.", {
        "entity_id": ["1"] * 5, "asym_id": ["A"] * 5, "seq_id": list("12345"),
        "mon_id": ["ALA", "ALA", "GLY", "ALA", "ALA"], "pdb_strand_id": ["X"] * 5,
        "pdb_seq_num": ["10", "11", "11", "12", "13"], "pdb_ins_code": [None, None, "A", None, None],
    })
    if protection:
        block.set_mmcif_category("_struct_conn.", {
            "id": ["cov1"], "conn_type_id": ["covale"], "ptnr1_label_asym_id": ["A"],
            "ptnr1_label_seq_id": ["3"], "ptnr2_label_asym_id": ["A"], "ptnr2_label_seq_id": ["4"],
        })
    loop = block.init_loop("_atom_site.", (
        "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id",
        "label_asym_id", "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "auth_asym_id",
        "auth_seq_id", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv", "pdbx_PDB_model_num",
    ))
    for model in (1, 2) if multi else (1,):
        for i, label in enumerate((2, 4)):
            for atom, point in zip(BACKBONE, [(0, 0, 0), (1.45, 0, 0), (2.1, 1.33, 0), (1.7, 2.45, 0)], strict=True):
                xyz = [f"{point[0] + i * 6.0:.8f}", f"{point[1]:.8f}", f"{point[2] + model:.8f}"]
                loop.add_row(["ATOM", str(loop.length() + 1), atom[0], atom, ".", "ALA", "A", "1",
                              str(label), "?", "X", str(11 + i), *xyz, "1.0", "27.14", str(model)])
    doc.write_file(str(path))


class DepositionGapTests(unittest.TestCase):
    def test_append_preserves_other_models_and_author_insertion(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            source, output = path / "source.cif", path / "repaired.cif"
            source_cif(source, multi=True)
            original = Deposition(source, model_number=2)
            (gap,), skipped = original.gaps(12)
            self.assertEqual((gap.start, gap.stop), (2, 3))
            self.assertEqual(gap.slots[0].author_key, ("X", "11", "A"))
            self.assertEqual([item["reason"] for item in skipped], ["terminus", "terminus"])
            atoms = [[(name, name[0], np.array([3.4, i * 0.9, 2.0])) for i, name in enumerate(BACKBONE)]]
            audit = original.append_gaps(output, [(gap, atoms)])
            repaired = Deposition(output, model_number=2)
            self.assertEqual([row for row in repaired.original if repaired.get(row, "id") in original.ids],
                             original.original)
            self.assertEqual(audit["observed_rows_preserved"], 16)
            self.assertEqual(audit["max_observed_displacement_angstrom"], 0.0)
            self.assertEqual(audit["selected_source_to_output_index"], [1, 2, 3, 4, 9, 10, 11, 12])
            self.assertEqual(len(repaired.groups[("A", 3)]), 4)
            self.assertEqual(original.link_endpoints(), repaired.link_endpoints())

    def test_linked_gap_is_skipped_even_with_known_sequence(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "source.cif"
            source_cif(source, protection=True)
            gaps, skipped = Deposition(source).gaps(12, "X")
            self.assertFalse(gaps)
            self.assertEqual([row["reason"] for row in skipped],
                             ["terminus", "unobserved_deposited_link_endpoint", "terminus"])

    def test_zero_occupancy_residue_is_reported_and_excluded_from_geometry(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "source.cif"
            source_cif(source, multi=True)
            original = Deposition(source)
            for index, row in enumerate(original.original[:4], start=100):
                placeholder = list(row)
                for tag, value in {
                    "id": str(index), "label_seq_id": "3", "label_comp_id": "GLY",
                    "pdbx_pdb_ins_code": "A", "occupancy": "0.00",
                }.items():
                    placeholder[original.tags[tag]] = value
                original.atom_loop.add_row(placeholder)
            original.block.set_mmcif_category("_pdbx_unobs_or_zero_occ_residues.", {
                "label_asym_id": ["A"], "label_seq_id": ["3"], "pdb_model_num": ["1"],
                "occupancy_flag": ["0"],
            })
            original.document.write_file(str(source))
            deposition = Deposition(source)
            self.assertTrue(np.isnan(deposition.backbone("A")[2]).all())
            _, observed = deposition.heavy_environment()
            self.assertEqual({entry[1] for entry in observed}, {"2", "4"})
            gaps, skipped = deposition.gaps(12)
            self.assertFalse(gaps)
            blocked = skipped[1]
            self.assertEqual(blocked["reason"], "zero_occupancy_atom_records")
            self.assertEqual(blocked["zero_occupancy_labels"], [3])
            self.assertEqual((blocked["first_label_seq_id"], blocked["last_label_seq_id"]), (3, 3))
            (observed_gap,), _ = Deposition(source, model_number=2).gaps(12)
            self.assertEqual((observed_gap.start, observed_gap.stop), (2, 3))

    def test_selected_chain_with_no_observed_residues_is_reported(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "source.cif"
            source_cif(source)
            original = Deposition(source)
            scheme = original.block.find_mmcif_category("_pdbx_poly_seq_scheme.")
            tags = list(scheme.tags)
            chain = tags.index("_pdbx_poly_seq_scheme.asym_id")
            author = tags.index("_pdbx_poly_seq_scheme.pdb_strand_id")
            for row in [list(record) for record in scheme]:
                row[chain], row[author] = "B", "Y"
                scheme.append_row(row)
            original.document.write_file(str(source))
            gaps, skipped = Deposition(source).gaps(12, chain_filter="Y")
            self.assertFalse(gaps)
            self.assertEqual(skipped, [{
                "label_asym_id": "B", "first_label_seq_id": 1, "last_label_seq_id": 5,
                "length": 5, "reason": "entire_chain_unobserved",
            }])

    def test_fixture_l_and_d_alanine_confirm_alpha_orientation(self):
        reference = Path(__file__).parent / "data" / "chemistry_d_ala_tripeptide.pdb"
        structure = gemmi.read_structure(str(reference))
        for residue in structure[0][0]:
            slot = Slot("A", "1", residue.seqid.num, "ALA", "A", str(residue.seqid.num), "")
            atoms = [(atom.name, atom.element.name, np.array([atom.pos.x, atom.pos.y, atom.pos.z]))
                     for atom in residue if not atom.element.is_hydrogen]
            points = {name: xyz for name, _, xyz in atoms}
            volume = signed_volume([points[key] for key in ("N", "CA", "C", "CB")])
            if residue.name == "ALA":
                self.assertGreater(volume, 1.0)
                self.assertTrue(check_stereochemistry([atoms], [slot])["passed"])
            elif residue.name == "DAL":
                self.assertLess(volume, -1.0)
                self.assertFalse(check_stereochemistry([atoms], [slot])["passed"])
            else:
                self.fail(f"unexpected stereochemistry fixture residue {residue.name}")

    def test_mirrored_alpha_is_rejected_and_correction_preserves_beta_and_backbone(self):
        names = ("N", "CA", "C", "O", "CB", "OG1", "CG2")
        coordinates = np.asarray([(1.4, 0, 0), (0, 0, 0), (0, 1.5, 0), (1, 1.9, 0),
                                  (-0.5, -0.6, 1.25), (-1, 0.6, 2.1), (0.7, -0.9, 2.1)])
        # Rotate the side chain around its Cα–N axis to mirror its position
        # across the backbone plane without inverting its own β center.
        coordinates[4:, 1:] *= -1
        atoms = [(name, name[0], xyz) for name, xyz in zip(names, coordinates, strict=True)]
        slot = Slot("A", "1", 3, "THR", "A", "3", "")
        initial = check_stereochemistry([atoms], [slot])
        self.assertEqual([r["center"] for r in initial["failed_centers"]], ["CA"])
        fixed = orient_alpha_sidechain(atoms)
        for old, new in zip(atoms[:4], fixed[:4], strict=True):
            np.testing.assert_array_equal(old[2], new[2])
        result = check_stereochemistry([fixed], [slot])
        self.assertTrue(result["passed"])
        self.assertEqual(result["centers_checked"], 2)

    def test_geometry_condition_does_not_look_inside_the_training_mask(self):
        try:
            from uniprotff.gap_repair.flow import condition
        except ImportError:
            self.skipTest("optional Torch dependency")
        rng = np.random.default_rng(81)
        known = rng.normal(size=(10, 4, 3)).astype(np.float32)
        partner = rng.normal(size=(3, 3)).astype(np.float32)
        frame, observed = condition(known, 3, 6, partner)
        masked = known.copy()
        masked[3:6] = np.nan
        new_frame, unknown = condition(masked, 3, 6, partner)
        np.testing.assert_array_equal(frame.origin, new_frame.origin)
        np.testing.assert_array_equal(frame.basis, new_frame.basis)
        for key, value in observed.items():
            np.testing.assert_array_equal(value, unknown[key])
        self.assertTrue(np.any(unknown["context"][:, 3] == 1))


if __name__ == "__main__":
    unittest.main()
