from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gemmi

from uniprotff.c_type_heme import identify_c_type_heme


def annotated_site(path, *, distal="HIS"):
    """Minimal annotated geometry for testing link selection and no-distance fallback."""
    structure=gemmi.Structure()
    model=gemmi.Model(1)
    chain=gemmi.Chain("A")
    definitions=[
        ("CYS",1,[("SG","S",(4.81,0.,0.))]),
        ("ALA",2,[("CA","C",(8.,0.,0.))]),
        ("ALA",3,[("CA","C",(9.,0.,0.))]),
        ("CYS",4,[("SG","S",(-4.81,0.,0.))]),
        ("HIS",5,[("NE2","N",(0.,0.,2.))]),
        (distal,6,[("NE2" if distal=="HIS" else "SD","N" if distal=="HIS" else "S",(0.,0.,-2.))]),
        ("HEC",7,[("FE","Fe",(0.,0.,0.)),("CAB","C",(3.,0.,0.)),("CAC","C",(-3.,0.,0.))]),
    ]
    for name,index,atoms in definitions:
        residue=gemmi.Residue()
        residue.name,residue.seqid,residue.het_flag=name,gemmi.SeqId(index," "),"H" if name=="HEC" else "A"
        for identity,element,xyz in atoms:
            atom=gemmi.Atom()
            atom.name,atom.element,atom.pos=identity,gemmi.Element(element),gemmi.Position(*xyz)
            residue.add_atom(atom)
        chain.add_residue(residue)
    model.add_chain(chain)
    structure.add_model(model)
    for i,(partner,atom,heme,kind) in enumerate((
        (1,"SG","CAB",gemmi.ConnectionType.Covale),(4,"SG","CAC",gemmi.ConnectionType.Covale),
        (5,"NE2","FE",gemmi.ConnectionType.MetalC),(6,"NE2" if distal=="HIS" else "SD","FE",gemmi.ConnectionType.MetalC),
    ),start=1):
        row=gemmi.Connection()
        row.name,row.type,row.asu=f"test{i}",kind,gemmi.Asu.Same
        name=definitions[partner-1][0]
        row.partner1=gemmi.AtomAddress("A",gemmi.SeqId(partner," "),name,atom)
        row.partner2=gemmi.AtomAddress("A",gemmi.SeqId(7," "),"HEC",heme)
        structure.connections.append(row)
    structure.setup_entities()
    structure.make_mmcif_document().write_file(str(path))


class NativeCTypeHemeTests(unittest.TestCase):
    def test_deposited_links_classify_cys_and_two_axial_histidines(self):
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/"c-heme.cif"
            annotated_site(source)
            model,peptide,atom_ids,sites=identify_c_type_heme(source)
            site,=sites
            self.assertEqual(site["cys"],{"CAB":("A","1","CYS"),"CAC":("A","4","CYS")})
            self.assertEqual(site["proximal"],("A","5","HIS"))
            self.assertEqual(site["distal"],("A","6","HIS"))
            self.assertEqual(sorted(row["kind"] for row in site["connections"]),
                             ["axial_coordination"]*2+["thioether"]*2)
            self.assertEqual(len(atom_ids),9)

    def test_his_met_axial_shell_does_not_match_bis_histidine_library(self):
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/"his-met.cif"
            annotated_site(source,distal="MET")
            with self.assertRaisesRegex(ValueError,"two His NE2 axial links"):
                identify_c_type_heme(source)


if __name__=="__main__":
    unittest.main()
