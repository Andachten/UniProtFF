"""Regression tests for conservative, stereospecific ncAA atom reconstruction."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gemmi
import numpy as np

from uniprotff._ncaa_geometry import load_ncaa_geometry
from uniprotff.preparation import prepare_structure


PROJECT = Path(__file__).resolve().parents[1]
CCD = PROJECT / "downloads" / "ccd"
MSE = PROJECT / "tests/data/chemistry_mse_tripeptide.pdb"
DAL_ALY = PROJECT / "tests/data/chemistry_dal_aly.cif"


def _remove(residue, atom_name):
    atom = residue[atom_name][0]
    point = np.array(tuple(atom.pos))
    residue.remove_atom(atom.name, atom.altloc, atom.element)
    return point


def _write(structure, path):
    structure.make_mmcif_document().write_file(str(path))


@unittest.skipUnless(find_spec("pdbfixer"), "requires project-local PDBFixer")
class NcaaGeometryTests(unittest.TestCase):
    def _require_ccd(self, *names):
        if not all((CCD / f"{name}.cif").is_file() for name in names):
            self.skipTest("requires the corresponding project-local wwPDB CCD files")

    def test_selenium_d_side_chain_and_acetyl_atoms_recover_observed_geometry(self):
        self._require_ccd("MSE", "DAL", "ALY")
        for source, code, missing in ((MSE, "MSE", ("SE",)), (DAL_ALY, "DAL", ("CB",)),
                                      (DAL_ALY, "ALY", ("OH", "CH3"))):
            with self.subTest(resname=code), TemporaryDirectory() as temporary:
                path, output = (Path(temporary) / f"{name}.cif" for name in ("missing", "prepared"))
                structure = gemmi.read_structure(str(source))
                residue = next(residue for residue in structure[0][0] if residue.name == code)
                withheld = {name: _remove(residue, name) for name in missing}
                _write(structure, path)
                report = prepare_structure(path, output, ccd_path=CCD)
                atoms = [row for row in report["added_atoms"] if row["resname"] == code]
                self.assertEqual({atom["atom"] for atom in atoms}, set(missing))
                for atom in atoms:
                    self.assertEqual(len(atom["template_sha256"]), 64)
                    self.assertGreaterEqual(len(atom["anchor_atoms"]), 3)
                    self.assertLess(np.linalg.norm(atom["position_angstrom"] - withheld[atom["atom"]]), 0.25)
                self.assertEqual(atoms[0]["stereocenters"]["CA"], "R" if code == "DAL" else "S")
                self.assertEqual(len(report["observed_atom_mapping"]),
                                 sum(len(residue) for chain in structure[0] for residue in chain))

    def test_missing_atoms_take_their_own_alternate_location(self):
        self._require_ccd("MSE")
        with TemporaryDirectory() as temporary:
            path, output = (Path(temporary) / f"{name}.cif" for name in ("missing", "prepared"))
            structure = gemmi.read_structure(str(MSE))
            residue = structure[0][0][1]
            _remove(residue, "SE")
            site = residue["CG"][0]
            site.altloc, site.occ = "A", 0.6
            other = site.clone()
            other.altloc, other.occ = "B", 0.4
            other.pos.x += 0.07
            residue.add_atom(other)
            structure.assign_serial_numbers()
            _write(structure, path)
            report = prepare_structure(path, output, ccd_path=CCD)
            self.assertEqual({row["altloc"] for row in report["added_atoms"] if row["atom"] == "SE"}, {"A", "B"})
            model = gemmi.read_structure(str(output))[0]
            self.assertEqual({a.altloc for a in model[0][1]["CG"]}, {"A", "B"})
            final = [a for c in model for r in c for a in r]
            for row in report["observed_atom_mapping"]:
                self.assertEqual(list(final[row["prepared"]["model_atom_index"] - 1].pos),
                                 row["source"]["position_angstrom"])

    def test_deposited_endpoint_and_unobserved_residue_are_diagnosed(self):
        self._require_ccd("MSE")
        with TemporaryDirectory() as temporary:
            path, output = (Path(temporary) / f"{name}.cif" for name in ("missing", "prepared"))
            structure = gemmi.read_structure(str(MSE))
            chain = structure[0][0]
            connection = gemmi.Connection()
            connection.name = "deposited_missing_sidechain_link"
            connection.type, connection.asu = gemmi.ConnectionType.Covale, gemmi.Asu.Same
            connection.partner1 = gemmi.AtomAddress("A", chain[1].seqid, "MSE", "SE", "\0")
            connection.partner2 = gemmi.AtomAddress("A", chain[2].seqid, "ALA", "CB", "\0")
            connection.reported_distance = 1.9
            structure.connections.append(connection)
            links = structure.make_mmcif_document().sole_block().get_mmcif_category("_struct_conn.")
            _remove(chain[1], "SE")
            document = structure.make_mmcif_document()
            document.sole_block().set_mmcif_category("_struct_conn.", links)
            loop = document.sole_block().init_loop("_pdbx_unobs_or_zero_occ_residues.",
                                                  ["PDB_model_num", "auth_comp_id", "auth_asym_id",
                                                   "auth_seq_id", "PDB_ins_code"])
            loop.add_row(["1", "HYP", "A", "10", "B"])
            document.write_file(str(path))
            report = prepare_structure(path, output, ccd_path=CCD)
            self.assertFalse(any(row["atom"] == "SE" for row in report["added_atoms"]))
            self.assertTrue(any(row.get("reason") == "deposited_link_endpoint_unobserved"
                                for row in report["diagnostics"]))
            self.assertTrue(any(row["code"] == "unobserved_modified_residue" and row["residue"] == "10B"
                                for row in report["diagnostics"]))
            deposited, = gemmi.read_structure(str(output)).connections
            self.assertEqual(deposited.name, connection.name)
            self.assertEqual(deposited.partner1.atom_name, "SE")

    def test_sparse_frame_and_wrong_observed_handedness_are_not_guessed(self):
        self._require_ccd("DAL", "ALY")
        for mode in ("sparse", "mirrored"):
            with self.subTest(mode=mode), TemporaryDirectory() as temporary:
                path, output = (Path(temporary) / f"{name}.cif" for name in ("missing", "prepared"))
                structure = gemmi.read_structure(str(DAL_ALY))
                residue = structure[0][0][1]
                if mode == "sparse":
                    _remove(residue, "CB")
                    _remove(residue, "N")
                    _remove(residue, "O")
                else:
                    center = np.array(tuple(residue["CA"][0].pos))
                    first, second = (np.array(tuple(residue[name][0].pos)) - center for name in ("N", "C"))
                    normal = np.cross(first, second)
                    normal /= np.linalg.norm(normal)
                    side = residue["CB"][0]
                    point = np.array(tuple(side.pos))
                    side.pos = gemmi.Position(*(point - 2 * np.dot(point - center, normal) * normal))
                    _remove(residue, "O")
                _write(structure, path)
                report = prepare_structure(path, output, ccd_path=CCD)
                self.assertFalse(any(row["resname"] == "DAL" for row in report["added_atoms"]))
                evidence = [row for row in report["diagnostics"] if row.get("resname") == "DAL"]
                self.assertTrue(any(row.get("reason") == "insufficient_local_geometry" for row in evidence))
                if mode == "mirrored":
                    self.assertTrue(any("chirality" in row.get("detail", "") for row in evidence))

    def test_pdb_missing_whole_residue_record_is_reported_without_adding_it(self):
        self._require_ccd("MSE")
        with TemporaryDirectory() as temporary:
            path, output = Path(temporary) / "missing.pdb", Path(temporary) / "prepared.cif"
            path.write_text("REMARK 465     HYP A    10B\n" + MSE.read_text())
            report = prepare_structure(path, output, ccd_path=CCD)
            unseen = [row for row in report["diagnostics"] if row["code"] == "unobserved_modified_residue"]
            self.assertEqual([(row["resname"], row["chain"], row["residue"]) for row in unseen],
                             [("HYP", "A", "10B")])
            self.assertFalse(any(residue.name == "HYP" for chain in gemmi.read_structure(str(output))[0]
                                 for residue in chain))

    def test_declared_d_label_does_not_approve_a_reflected_ccd_template(self):
        self._require_ccd("DAL")
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "mirrored-DAL.cif"
            document = gemmi.cif.read(str(CCD / "DAL.cif"))
            coordinates = document.sole_block().find_values("_chem_comp_atom.pdbx_model_Cartn_x_ideal")
            for index, value in enumerate(coordinates):
                coordinates[index] = str(-gemmi.cif.as_number(value))
            document.write_file(str(path))
            templates, issues = load_ncaa_geometry(DAL_ALY, {"DAL"}, ccd_path=path)
            self.assertNotIn("DAL", templates)
            self.assertIn("RDKit assigns stereochemistry inconsistent", issues["DAL"])
