from pathlib import Path
import unittest

import gemmi

from uniprotff.chromophore import _atom_records, find_chromophores, render_chromophore


def site(residue, resname, atom=None):
    result = {"chain": "A", "residue": str(residue), "resname": resname}
    if atom is not None:
        result["atom"] = atom
    return result


def connection(first, second, kind="covalent"):
    return {
        "kind": kind, "atoms": [first, second], "order": 1.0, "confidence": "annotated",
        "source": "mmCIF _struct_conn", "distance_angstrom": 1.33,
    }


class ChromophoreTests(unittest.TestCase):
    def test_partners_preserve_annotation_and_identity(self):
        report = {
            "residues": [site(64, "PHE"), site(66, "CRO"), site(68, "VAL"), site(69, "GLN")],
            "connections": [
                connection(site(64, "PHE", "C"), site(66, "CRO", "N1")),
                connection(site(66, "CRO", "C3"), site(68, "VAL", "N")),
                connection(site(66, "CRO", "C3"), site(66, "CRO", "O3")),
                connection(site(66, "CRO", "OH"), site(69, "GLN", "OE1"), kind="coordination"),
            ],
        }
        crop, = find_chromophores(report)
        self.assertEqual(crop["precursors"], ["THR", "TYR", "GLY"])
        links = [(c["chromophore_atom"], c["partner"]["residue"], c["partner"]["atom"])
                 for c in crop["covalent_connections"]]
        self.assertEqual(links, [("C3", "68", "N"), ("N1", "64", "C")])
        self.assertEqual(crop["structure_evidence"]["unobserved_attachment_atoms"], [])
        self.assertEqual(crop["structure_evidence"]["protonation"], "undetermined_from_heavy_atom_structure")

    def test_unobserved_attachments_are_recorded(self):
        crop, = find_chromophores({"residues": [site(66, "CRO")]})
        self.assertEqual(crop["covalent_connections"], [])
        self.assertEqual(crop["structure_evidence"]["unobserved_attachment_atoms"], ["N1", "C3"])
        self.assertEqual(find_chromophores({"residues": [site(66, "TYR")]}), [])

    def test_renderer_represents_the_analyzed_altloc(self):
        structure = gemmi.read_pdb_string(
            "HETATM    1  OH ACRO A  66       1.000   0.000   0.000  0.40 10.00           O  \n"
            "HETATM    2  OH BCRO A  66       2.000   0.000   0.000  0.60 10.00           O  \nEND\n"
        )
        positions = _atom_records(structure[0], {("A", "66", "CRO"): "A"})
        self.assertEqual(positions[("A", "66", "CRO", "OH")].pos.x, 1.0)

    def test_renderer_rejects_analysis_from_other_model(self):
        source = Path("source.cif")
        with self.assertRaisesRegex(ValueError, "selected structure and model"):
            render_chromophore(source, Path("output.png"), analysis={"source": str(source), "model": 2})
