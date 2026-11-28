from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from uniprotff._glycosylation import glycan_links
from uniprotff._gromacs_pairs import with_explicit_14_charges
from uniprotff.structures import inspect_structure
from uniprotff.topology import _read_topology


_BRANCH_ONLY = """data_carbohydrates
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_model_num
HETATM 1 O O4 . NAG B 2 . 0.0 0.0 0.0 1.0 0.0 X 41 1
HETATM 2 C C1 . BMA B 2 . 1.4 0.0 0.0 1.0 0.0 X 42 1
HETATM 3 O O4 . NAG C 2 . 0.0 5.0 0.0 1.0 0.0 Y 50 1
HETATM 4 C C1 . BMA C 2 . 1.4 5.0 0.0 1.0 0.0 Y 51 1
loop_
_pdbx_branch_scheme.asym_id
_pdbx_branch_scheme.entity_id
_pdbx_branch_scheme.mon_id
_pdbx_branch_scheme.num
_pdbx_branch_scheme.pdb_asym_id
_pdbx_branch_scheme.pdb_seq_num
_pdbx_branch_scheme.auth_seq_num
B 2 NAG 1 X 41 100
B 2 BMA 2 X 42 100
C 2 NAG 1 Y 50 200
C 2 BMA 2 Y 51 200
loop_
_pdbx_entity_branch_link.link_id
_pdbx_entity_branch_link.entity_id
_pdbx_entity_branch_link.entity_branch_list_num_1
_pdbx_entity_branch_link.comp_id_1
_pdbx_entity_branch_link.atom_id_1
_pdbx_entity_branch_link.entity_branch_list_num_2
_pdbx_entity_branch_link.comp_id_2
_pdbx_entity_branch_link.atom_id_2
1 2 1 NAG O4 2 BMA C1
"""


class GlycosylationTests(unittest.TestCase):
    def test_branch_records_map_to_each_deposited_chain(self):
        with TemporaryDirectory() as working:
            source = Path(working) / "branched.cif"
            source.write_text(_BRANCH_ONLY, encoding="utf-8")
            links = inspect_structure(source)["connections"]
            self.assertEqual([row["source"] for row in links], ["_pdbx_entity_branch_link"] * 2)
            topology, *_ = _read_topology(source, 1, None)
            connected = glycan_links(topology)
            self.assertEqual([
                (link.donor.residue.chain.id, link.donor.residue.id, link.acceptor.residue.id)
                for link in connected
            ], [("X", "42", "41"), ("Y", "51", "50")])

    def test_gromacs_preserves_independent_coulomb_scales(self):
        first, second, third = [SimpleNamespace(idx=i, charge=q) for i, q in enumerate((0.5, -0.3, 0.4))]

        def adjustment(atom1, atom2, scale):
            values = SimpleNamespace(chgscale=scale, sigma=3.0, epsilon=0.1)
            return SimpleNamespace(atom1=atom1, atom2=atom2, type=values)

        molecule = SimpleNamespace(adjusts=[adjustment(first, third, 1 / 1.2), adjustment(second, third, 1)])
        gromacs = SimpleNamespace(split=lambda: [(molecule, {0})])
        lines = with_explicit_14_charges(
            "[ moleculetype ]\nsolute 3\n[ pairs ]\n1 3 1 0.3 0.4184\n3 2 1 0.3 0.4184\n", gromacs,
        ).splitlines()
        first_row, second_row = [list(map(float, row.split())) for row in lines[3:]]
        self.assertEqual(first_row[:3], [1, 3, 2])
        self.assertAlmostEqual(first_row[3] * first_row[4] * first_row[5], 0.5 * 0.4 / 1.2)
        self.assertEqual(second_row[:3], [3, 2, 2])
        self.assertAlmostEqual(second_row[3] * second_row[4] * second_row[5], -0.3 * 0.4)
        self.assertEqual(second_row[6:], [0.3, 0.4184])
