import tempfile
import unittest
from math import pi
from pathlib import Path

import openmm as mm
from rdkit import Chem
from rdkit.Chem import AllChem

from uniprotff._d_alanine import reflect_ff19sb_d_residues
from uniprotff.topology import assemble_topology


def _test_peptide(path, sequence, aliases, alpha_only=False):
    peptide = Chem.MolFromSequence(sequence)
    for atom in peptide.GetAtoms():
        info = atom.GetPDBResidueInfo()
        info.SetChainId("A")
        if info.GetResidueNumber() in aliases:
            info.SetResidueName(aliases[info.GetResidueNumber()])
            if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED and (
                not alpha_only or info.GetName().strip() == "CA"
            ):
                atom.InvertChirality()
    peptide = Chem.AddHs(peptide)
    if AllChem.EmbedMolecule(peptide, randomSeed=7417) != 0:
        raise RuntimeError("could not embed the synthetic D peptide")
    AllChem.MMFFOptimizeMolecule(peptide, maxIters=400)
    path.write_text(Chem.MolToPDBBlock(Chem.RemoveHs(peptide), flavor=4))
    return path


class AmberDResidueTests(unittest.TestCase):
    def test_terminal_and_internal_stereochemical_templates(self):
        with tempfile.TemporaryDirectory() as scratch:
            source = _test_peptide(Path(scratch) / "d.pdb", "VTF", {1: "DVA", 2: "DTH", 3: "DPN"})
            ir = assemble_topology(source, forcefield="ff19sb")
        n, internal, c = ir.provenance["d_residues"]
        self.assertEqual([row["peptide_position"] for row in (n, internal, c)],
                         ["n_terminal", "internal", "c_terminal"])
        self.assertEqual([row["parent_template"] for row in (n, internal, c)], ["NVAL", "THR", "CPHE"])
        self.assertEqual([row["cmap_grid_size"] for row in (n, internal, c)], [None, 24, None])
        self.assertEqual([(row["center"], row["ccd_cip"]) for row in internal["stereocenters"]],
                         [("CA", "R"), ("CB", "S")])
        self.assertGreater(internal["independent_torsions"]["proper"], 0)
        self.assertGreater(internal["independent_torsions"]["improper"], 0)

    def test_alpha_only_flip_is_not_d_threonine(self):
        with tempfile.TemporaryDirectory() as scratch:
            source = _test_peptide(Path(scratch) / "epimer.pdb", "GTG", {2: "DTH"}, alpha_only=True)
            with self.assertRaisesRegex(ValueError, "CCD CB S stereochemistry"):
                assemble_topology(source, forcefield="ff19sb")

    def test_non_even_independent_potential_requires_evidence(self):
        with tempfile.TemporaryDirectory() as scratch:
            # Keep the parent atom types on a D geometry so the reflection hook can be
            # exercised with an asymmetric torsion that is absent from stock ff19SB.
            source = _test_peptide(Path(scratch) / "parent.pdb", "GTG", {2: "THR"})
            ir = assemble_topology(source, forcefield="ff19sb")
        records = {
            idx: {**source, "resname": "DTH"} if source["resname"] == "THR" else source
            for idx, source in ir.source_atoms.items()
        }
        force = next(f for f in ir.system.getForces() if isinstance(f, mm.PeriodicTorsionForce))
        terms = (force.getTorsionParameters(index) for index in range(force.getNumTorsions()))
        existing = next(
            row for row in terms
            if any(records.get(atom, {}).get("resname") == "DTH" for atom in row[:4])
        )
        force.addTorsion(*existing[:4], 2, pi / 2, 1.0)
        with self.assertRaisesRegex(ValueError, "not invariant under geometric reflection"):
            reflect_ff19sb_d_residues(
                ir.topology, ir.system, ir.positions, records, ir.reference_types, ir.template_names,
            )
