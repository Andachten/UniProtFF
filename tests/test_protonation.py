from importlib.util import find_spec
from io import StringIO
from pathlib import Path
import unittest

import numpy as np
from openmm import NonbondedForce, Platform, app, unit
from rdkit import Chem
from rdkit.Chem import AllChem

from uniprotff.protonation import add_planned_hydrogens, plan_protonation


FIXTURE = Path(__file__).parent / "data" / "chemistry_ala_tripeptide.pdb"


def peptide():
    molecule = Chem.AddHs(Chem.MolFromFASTA("ACDHKEA"))
    if AllChem.EmbedMolecule(molecule, randomSeed=208271) != 0:
        raise RuntimeError("cannot embed the fixed regression peptide")
    AllChem.MMFFOptimizeMolecule(molecule, maxIters=500)
    return app.PDBFile(StringIO(Chem.MolToPDBBlock(Chem.RemoveHs(molecule))))


def sidechain(plan, name):
    row, = [row for row in plan.report["sites"] if row["resname"] == name]
    return row


class ProtonationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = peptide()
        cls.platform = Platform.getPlatformByName("Reference")

    def test_acid_base_transitions_change_native_amber_system(self):
        first = self.sample
        ff = app.ForceField("amber19-all.xml")
        outcomes = []
        for ph in (3., 7., 11.):
            plan = plan_protonation(first.topology, first.positions, ph=ph)
            model = app.Modeller(first.topology, first.positions)
            report = add_planned_hydrogens(model, plan, platform=self.platform)
            system = ff.createSystem(model.topology, nonbondedMethod=app.NoCutoff)
            outcomes.append((report, system.getNumParticles()))
        self.assertEqual([sidechain(plan_protonation(first.topology, first.positions, ph=p), "GLU")["state"]
                          for p in (3., 7.)], ["GLH", "GLU"])
        self.assertEqual([sidechain(plan_protonation(first.topology, first.positions, ph=p), "LYS")["state"]
                          for p in (7., 11.)], ["LYS", "LYN"])
        self.assertGreater(outcomes[0][1], outcomes[1][1])
        self.assertGreater(outcomes[1][1], outcomes[2][1])

    def test_nonbonded_zinc_does_not_create_a_bond_and_switches_thiolate(self):
        sample = peptide()
        topology = sample.topology
        donor, = (atom for atom in topology.atoms() if atom.residue.name == "CYS" and atom.name == "SG")
        ion = topology.addAtom("ZN", app.element.zinc, topology.addResidue("ZN", topology.addChain("Z"), "1"))
        xyz = np.asarray(sample.positions.value_in_unit(unit.angstrom))
        positions = np.vstack((xyz, xyz[donor.index] + [2.32, 0, 0])) * unit.angstrom
        edge = (donor.index, ion.index)
        explicit = plan_protonation(topology, positions, ph=6.0, metal_contacts=[edge])
        inferred = plan_protonation(topology, positions, ph=6.0,
                                   metal_contacts=[{"atoms":edge,"source":"distance","confidence":"low"}])
        self.assertEqual(sidechain(explicit, "CYS")["state"], "CYM")
        self.assertEqual(sidechain(inferred, "CYS")["state"], "CYS")
        self.assertEqual(sidechain(explicit, "CYS")["metal_evidence"][0]["coordination_model"], "nonbonded")
        model = app.Modeller(topology, positions)
        applied = add_planned_hydrogens(model, explicit, platform=self.platform)
        self.assertFalse(any({a.name,b.name} == {"SG","ZN"} for a,b in model.topology.bonds()))
        self.assertFalse(any(a.residue.name == "CYS" and a.name == "HG" for a in model.topology.atoms()))
        self.assertFalse(any(row["resname"] == "CYS" and row["atom"] == "HG" for row in applied["added_hydrogens"]))
        self.assertLess(applied["maximum_observed_atom_displacement_angstrom"],1e-6)
        protonated = app.Modeller(topology, positions)
        add_planned_hydrogens(protonated, inferred, platform=self.platform)
        donor, = (atom.index for atom in protonated.topology.atoms() if atom.name == "SG")
        zinc, = (atom.index for atom in protonated.topology.atoms() if atom.name == "ZN")
        with self.assertRaisesRegex(ValueError,"would remove deposited protons"):
            plan_protonation(protonated.topology, protonated.positions, ph=6.0, metal_contacts=[(donor,zinc)])

    def test_charmm_acid_and_lysine_patches_produce_native_site_templates(self):
        first = self.sample
        ff = app.ForceField("charmm36_2024.xml")
        for ph, expected in (
            (3., {("ASP", "HD2"): 0.44, ("GLU", "HE2"): 0.44}),
            (11., {("LYS", "NZ"): -0.96, ("LYS", "HZ1"): 0.34}),
        ):
            plan = plan_protonation(first.topology, first.positions, ph=ph)
            model = app.Modeller(first.topology, first.positions)
            add_planned_hydrogens(model, plan, platform=self.platform)
            system = ff.createSystem(model.topology)
            self.assertEqual(system.getNumParticles(), model.topology.getNumAtoms())
            force, = [force for force in system.getForces() if isinstance(force, NonbondedForce)]
            charges = {(atom.residue.name, atom.name): force.getParticleParameters(atom.index)[0].value_in_unit(unit.elementary_charge)
                       for atom in model.topology.atoms()}
            for identity, charge in expected.items():
                self.assertAlmostEqual(charges[identity], charge)

    @unittest.skipUnless(find_spec("propka"), "requires the project-local PROPKA package")
    def test_native_propka_has_bijective_terminal_residue_mapping(self):
        source = app.PDBFile(str(FIXTURE))
        plan = plan_protonation(source.topology, source.positions, method="propka")
        values = plan.report["terminal_pka_predictions"]
        self.assertEqual([(v["chain"], v["residue"], v["site"]) for v in values], [("A", "1", "N+"), ("A", "3", "C-")])
        self.assertAlmostEqual(values[0]["predicted_pka"], 7.86, places=1)


if __name__ == "__main__":
    unittest.main()
