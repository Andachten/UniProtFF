from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gemmi
import numpy as np

from uniprotff.chemistry import analyze_structure
from uniprotff.cluster import build_cluster
from uniprotff.preparation import prepare_structure
from uniprotff.structures import inspect_structure, isolate_residue
from uniprotff.topology import _read_topology, assemble_topology


FIXTURE = Path(__file__).parent / "data" / "chemistry_ala_tripeptide.pdb"


def split_bad_peptide(path, *, alternates=False):
    source = gemmi.read_structure(str(FIXTURE))
    chain = source[0][0]
    fragment = chain.clone()
    for index, residue in enumerate(fragment, start=11):
        residue.seqid = gemmi.SeqId(index, " ")
        for atom in residue:
            atom.pos.x += 15
        chain.add_residue(residue.clone())
    chain[1].remove_atom("CB", "\0", gemmi.Element("C"))
    chain[2].remove_atom("OXT", "\0", gemmi.Element("O"))
    chain[-1].remove_atom("OXT", "\0", gemmi.Element("O"))
    if alternates:
        site = chain[1]["CA"][0]
        site.altloc, site.occ = "A", 0.6
        alternate = site.clone()
        alternate.altloc, alternate.occ = "B", 0.4
        alternate.pos.y += 0.08
        chain[1].add_atom(alternate)
    source.setup_entities()
    if path.suffix == ".pdb":
        path.write_text(source.make_pdb_string())
    else:
        source.make_mmcif_document().write_file(str(path))


def add_component(structure, chain, name, residue_id, atoms):
    residue = gemmi.Residue()
    residue.name, residue.seqid, residue.het_flag = name, gemmi.SeqId(residue_id, " "), "H"
    for atom_name, element, position in atoms:
        atom = gemmi.Atom()
        atom.name, atom.element, atom.pos = atom_name, gemmi.Element(element), gemmi.Position(*position)
        residue.add_atom(atom)
    chain.add_residue(residue)
    structure.assign_serial_numbers()


@unittest.skipUnless(find_spec("pdbfixer"), "requires the optional project-local PDBFixer")
class RepairTests(unittest.TestCase):
    def test_missing_heavy_atom_and_split_caps_preserve_source(self):
        for suffix in (".pdb", ".cif"):
            with self.subTest(suffix=suffix), TemporaryDirectory() as location:
                work = Path(location)
                source = work / f"dirty{suffix}"
                split_bad_peptide(source, alternates=True)
                output = work / "prepared.cif"
                result = prepare_structure(source, output)
                loaded = gemmi.read_structure(str(output), merge_chain_parts=False)
                self.assertEqual([chain.name for chain in loaded[0]], ["A", "A_part2"])
                self.assertEqual(result["breaks"][0]["reason"], "discontinuous_backbone")
                self.assertEqual({(row["chain"], row["residue"]) for row in result["caps"]}, {("A", "3"), ("A_part2", "13")})
                self.assertEqual({row["altloc"] for row in result["added_atoms"] if row["atom"] == "CB"}, {"A", "B"})
                self.assertEqual({row["source"]["chain"] for row in result["observed_atom_mapping"]}, {"A"})
                for chain in loaded[0]:
                    terminal = chain[-1]
                    new_oxygen = terminal["OXT"][0].pos - terminal["C"][0].pos
                    self.assertAlmostEqual(new_oxygen.length(), 1.25, places=8)
                    self.assertAlmostEqual(np.rad2deg(gemmi.calculate_angle(
                        terminal["CA"][0].pos, terminal["C"][0].pos, terminal["OXT"][0].pos,
                    )), 117.0, places=7)
                    self.assertGreater(np.rad2deg(gemmi.calculate_angle(
                        terminal["O"][0].pos, terminal["C"][0].pos, terminal["OXT"][0].pos,
                    )), 100.0)
                final = [a for c in loaded[0] for r in c for a in r]
                for row in result["observed_atom_mapping"]:
                    atom = final[row["prepared"]["model_atom_index"] - 1]
                    self.assertEqual([atom.pos.x, atom.pos.y, atom.pos.z], row["source"]["position_angstrom"])


class PreserveTests(unittest.TestCase):
    def test_alternate_specific_metal_link_never_moves_to_the_other_conformer(self):
        with TemporaryDirectory() as location:
            root = Path(location)
            for suffix in (".cif", ".pdb"):
                with self.subTest(suffix=suffix):
                    source = root / f"source{suffix}"
                    structure = gemmi.Structure()
                    model = gemmi.Model(1)
                    chain = gemmi.Chain("A")
                    add_component(structure, chain, "MG", 1, [("MG", "Mg", (0., 0., 0.))])
                    add_component(structure, chain, "HOH", 2, [("O", "O", (2.2, 0., 0.))])
                    water = chain[-1]
                    site = water[0]
                    site.altloc, site.occ = "A", 0.6
                    alternative = site.clone()
                    alternative.altloc, alternative.occ, alternative.pos.x = "B", 0.4, 2.1
                    water.add_atom(alternative)
                    model.add_chain(chain)
                    structure.add_model(model)
                    structure.setup_entities()
                    structure.assign_serial_numbers()
                    link = gemmi.Connection()
                    link.name, link.type, link.asu = "mg-b-water", gemmi.ConnectionType.MetalC, gemmi.Asu.Same
                    link.partner1 = gemmi.AtomAddress("A", gemmi.SeqId(1, " "), "MG", "MG")
                    link.partner2 = gemmi.AtomAddress("A", gemmi.SeqId(2, " "), "HOH", "O", "B")
                    link.reported_distance = 2.1
                    structure.connections.append(link)
                    if suffix == ".cif":
                        structure.make_mmcif_document().write_file(str(source))
                    else:
                        source.write_text(structure.make_pdb_string())
                    output = root / f"prepared-{suffix[1:]}.cif"
                    prepare_structure(source, output, repair_missing_atoms=False, cap_breaks=False)
                    for model_path in (source, output):
                        connection, = inspect_structure(model_path)["connections"]
                        self.assertEqual(connection["second_altloc"], "B")
                        self.assertEqual(len(isolate_residue(model_path, chain_name="A", seqid="2", altloc="A")), 1)
                        with self.assertRaisesRegex(ValueError, "external MetalC"):
                            isolate_residue(model_path, chain_name="A", seqid="2", altloc="B")
                        for label, expected in (("A", 0), ("B", 1)):
                            self.assertEqual(len(analyze_structure(model_path, altloc=label)["connections"]), expected)
                            *_, contacts, covalent = _read_topology(model_path, 1, None, altloc=label)
                            self.assertEqual((len(contacts), len(covalent)), (expected, 0))

    def test_public_assembly_respects_an_annotated_disulfide_conformer(self):
        with TemporaryDirectory() as location:
            root = Path(location)
            structure = gemmi.read_structure(str(FIXTURE))
            first = structure[0][0]
            second = first.clone()
            second.name = "B"
            for residue in second:
                for atom in residue:
                    atom.pos.x += 14
            for chain, x, alternate_x in ((first, 0.0, 5.0), (second, 9.27, 7.03)):
                residue = chain[1]
                residue.name = "CYS"
                for label, occupancy, position in (("A", 0.6, x), ("B", 0.4, alternate_x)):
                    site = gemmi.Atom()
                    site.name, site.element = "SG", gemmi.Element("S")
                    site.altloc, site.occ, site.pos = label, occupancy, gemmi.Position(position, 2., 2.)
                    residue.add_atom(site)
            structure[0].add_chain(second)
            structure.setup_entities()
            structure.assign_serial_numbers()
            link = gemmi.Connection()
            link.name, link.type, link.asu = "b-disulfide", gemmi.ConnectionType.Disulf, gemmi.Asu.Same
            link.partner1 = gemmi.AtomAddress("A", gemmi.SeqId(2, " "), "CYS", "SG", "B")
            link.partner2 = gemmi.AtomAddress("B", gemmi.SeqId(2, " "), "CYS", "SG", "B")
            link.reported_distance = 2.03
            structure.connections.append(link)
            source = root / "cys.cif"
            structure.make_mmcif_document().write_file(str(source))
            for label, expected in (("A", 0), ("B", 1)):
                cluster = build_cluster(source, chain_name="A", seqid="2", altloc=label) if expected else None
                topology = assemble_topology(source, forcefield="ff19sb", cluster=cluster)
                edges = [(a, b) for a, b in topology.topology.bonds() if a.name == b.name == "SG"]
                self.assertEqual(len(edges), expected)
                if expected:
                    a, b = edges[0]
                    self.assertEqual({topology.source_atoms[atom.index]["altloc"] for atom in edges[0]}, {"B"})
                    self.assertAlmostEqual(np.linalg.norm(topology.positions_angstrom[a.index]
                                                          - topology.positions_angstrom[b.index]), 2.03)

    def test_pdb_conect_is_written_to_mmcif_with_original_double_bond(self):
        with TemporaryDirectory() as location:
            work = Path(location)
            source_structure = gemmi.read_structure(str(FIXTURE))
            ligand = gemmi.Chain("L")
            add_component(source_structure, ligand, "UX1", 10, [("C1", "C", (10., 0., 0.)), ("O1", "O", (11.2, 0., 0.))])
            source_structure[0].add_chain(ligand)
            source_structure.assign_serial_numbers()
            lig = source_structure[0][-1][0]
            source_structure.add_conect(lig[0].serial, lig[1].serial, 2)
            source = work / "source.pdb"
            options = gemmi.PdbWriteOptions(preserve_serial=True, conect_records=True)
            source.write_text(source_structure.make_pdb_string(options))
            output = work / "prepared.cif"
            report = prepare_structure(source, output, repair_missing_atoms=False, cap_breaks=False)
            connections = inspect_structure(output)["connections"]
            self.assertTrue(any(link["first_atom"] == "C1" and link["second_atom"] == "O1" for link in connections))
            block = gemmi.cif.read_file(str(output)).sole_block()
            self.assertIn("doub", list(block.find_values("_struct_conn.pdbx_value_order")))
            self.assertEqual(len(report["observed_atom_mapping"]), 18)

    def test_additive_filter_preserves_linked_or_close_components(self):
        with TemporaryDirectory() as location:
            work = Path(location)
            structure = gemmi.read_structure(str(FIXTURE))
            chain = gemmi.Chain("X")
            add_component(structure, chain, "GOL", 10, [("C1", "C", (40., 0., 0.))])
            add_component(structure, chain, "GOL", 11, [("O1", "O", (20., 0., 0.))])
            add_component(structure, chain, "ZN", 12, [("ZN", "Zn", (22.1, 0., 0.))])
            add_component(structure, chain, "HOH", 13, [("O", "O", (50., 0., 0.))])
            structure[0].add_chain(chain)
            structure.setup_entities()
            source = work / "source.cif"
            structure.make_mmcif_document().write_file(str(source))
            target = work / "prepared.cif"
            result = prepare_structure(source, target, repair_missing_atoms=False, cap_breaks=False,
                                       additive_policy="remove-crystallization")
            self.assertEqual([(row["resname"], row["residue"]) for row in result["removed_components"]], [("GOL", "10")])
            self.assertEqual(Counter(row["prepared"]["resname"] for row in result["observed_atom_mapping"])["HOH"], 1)
            self.assertTrue(any(row["code"] == "protected_crystallization_component" for row in result["diagnostics"]))


if __name__ == "__main__":
    unittest.main()
