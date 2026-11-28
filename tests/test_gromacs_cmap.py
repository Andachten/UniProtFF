import unittest

from parmed.topologyobjects import Atom, Cmap, CmapType

from uniprotff.topology import _gromacs_cmap_table


class GromacsCmapTests(unittest.TestCase):
    def test_reversed_type_sequences_each_keep_their_attached_grid(self):
        atoms = [Atom(name=kind, type=kind) for kind in ("A", "B", "C", "D", "E")]
        forward = Cmap(*atoms, type=CmapType(2, [0.0, 1.0, 2.0, 3.0]))
        reverse = Cmap(*reversed(atoms), type=CmapType(2, [4.0, 3.0, 2.0, 1.0]))
        include = '#include "/export/case.itp"'
        original = f"[ defaults ]\n1 2 yes 1 1\n\n[ cmaptypes ]\nwrong\n{include}\n[ system ]\nCase\n"
        out = _gromacs_cmap_table(original, (forward, reverse), include)
        self.assertIn("A B C D E  1  2  2\\\n0.0 4.184 8.368 12.552", out)
        self.assertIn("E D C B A  1  2  2\\\n16.736 12.552 8.368 4.184", out)
        self.assertIn(f"{include}\n[ system ]", out)

    def test_distinct_tables_for_the_same_ordered_types_are_rejected(self):
        atoms = [Atom(name=kind, type=kind) for kind in ("A", "B", "C", "D", "E")]
        first = Cmap(*atoms, type=CmapType(2, [0.0, 1.0, 2.0, 3.0]))
        second = Cmap(*atoms, type=CmapType(2, [4.0, 3.0, 2.0, 1.0]))
        with self.assertRaisesRegex(ValueError, "distinct CMAP grids share the ordered GROMACS atom types"):
            _gromacs_cmap_table("", (first, second), "#include")
