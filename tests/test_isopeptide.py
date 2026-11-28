import tempfile
import unittest
from pathlib import Path

import gemmi

from uniprotff.chemistry import analyze_structure
from uniprotff.cluster import build_cluster


PDB = Path(__file__).parent/'data/chemistry_isopeptide.pdb'


def _isopeptide(report):
    links = [link for link in report['connections'] if link.get('subtype') == 'isopeptide']
    (link,) = links
    return link


class IsopeptideTests(unittest.TestCase):
    def test_pdb_and_cif_preserve_explicit_connection_roles(self):
        pdb = analyze_structure(PDB)
        with tempfile.TemporaryDirectory() as directory:
            cif_path = Path(directory)/'gly-lys.cif'
            structure = gemmi.read_structure(str(PDB))
            structure.setup_entities()
            structure.assign_label_seq_id()
            structure.make_mmcif_document().write_file(str(cif_path))
            cif = analyze_structure(cif_path)
        for report, source in [(pdb, 'PDB LINK/SSBOND'), (cif, 'mmCIF _struct_conn')]:
            link = _isopeptide(report)
            self.assertEqual((link['kind'], link['order'], link['peptide']), ('covalent', 1.0, False))
            self.assertEqual((link['source'], link['confidence']), (source, 'annotated'))
            self.assertEqual(sum(row['peptide'] for row in report['connections']), 3)
            self.assertFalse(report['unresolved_connections'])
            self.assertEqual({(r['chain'], r['residue']) for r in report['targets']}, {('A', '2'), ('B', '2')})
        roles = _isopeptide(pdb)['isopeptide']
        self.assertEqual(roles, _isopeptide(cif)['isopeptide'])
        self.assertEqual((roles['acyl']['chain'], roles['acyl']['resname'], roles['acyl']['atom']), ('B', 'GLY', 'C'))
        self.assertEqual((roles['amine']['chain'], roles['amine']['resname'], roles['amine']['atom']), ('A', 'LYS', 'NZ'))

    def test_unannotated_covalent_distance_stays_a_candidate(self):
        rows = [row for row in PDB.read_text().splitlines() if not row.startswith('LINK')]
        with tempfile.TemporaryDirectory() as directory:
            pdb_path = Path(directory)/'without-link.pdb'
            pdb_path.write_text('\n'.join([*rows, '']))
            report = analyze_structure(pdb_path)
            self.assertTrue(all(link['peptide'] for link in report['connections']))
            (candidate,) = [link for link in report['candidate_connections'] if link.get('subtype') == 'isopeptide']
            self.assertEqual(candidate['confidence'], 'low')
            indices = [atom['model_atom_index'] for atom in candidate['atoms']]
            promoted = analyze_structure(pdb_path, overrides={'links': [{'atoms': indices}]})
        self.assertEqual(_isopeptide(promoted)['source'], 'user override')

    def test_amide_chemistry_and_source_mapping_from_either_chain(self):
        analysis = analyze_structure(PDB)
        roles = _isopeptide(analysis)['isopeptide']
        for chain, residue in [('A', 'LYS'), ('B', 'GLY')]:
            with self.subTest(chain=chain):
                model = build_cluster(PDB, chain_name=chain, seqid='2', resname=residue)
                self.assertEqual((model['charge'], model['multiplicity']), (0, 1))
                index_map = model['atom_map']['source_to_qm']
                mapped = {role: index_map[str(identity['model_atom_index'])] for role, identity in roles.items()}
                (link,) = [bond for bond in model['bonds'] if bond.get('subtype') == 'isopeptide']
                self.assertEqual(set(link['atoms']), set(mapped.values()))
                amine = mapped['amine']
                self.assertEqual(model['atoms'][amine]['formal_charge'], 0)
                neighbors = [idx for bond in model['bonds'] if amine in bond['atoms']
                             for idx in bond['atoms'] if idx != amine]
                self.assertEqual(sum(model['atoms'][idx]['element'] == 'H' for idx in neighbors), 1)
                self.assertFalse(any(atom['name'] == 'OXT' for atom in model['atoms']))
                self.assertFalse(model['warnings'])

    def test_explicit_acyl_oxygen_conflict_fails_capping(self):
        rows = PDB.read_text().splitlines()
        oxygen = next(row for row in rows if row.startswith('ATOM') and row[12:16].strip() == 'O'
                      and row[21:26] == 'B   2')
        rows.insert(-2, oxygen[:6] + '   54' + oxygen[11:12] + ' OXT' + oxygen[16:])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'conflicting-oxygen.pdb'
            path.write_text('\n'.join([*rows, '']))
            with self.assertRaisesRegex(ValueError, 'isopeptide acyl carbon.*OXT'):
                build_cluster(path, chain_name='A', seqid='2')


if __name__ == '__main__':
    unittest.main()
