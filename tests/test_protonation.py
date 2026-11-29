from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from openmm import NonbondedForce, Platform, app, unit
from rdkit import Chem
from rdkit.Chem import AllChem

from uniprotff.cluster import build_cluster
from uniprotff.protonation import add_planned_hydrogens, plan_protonation
from uniprotff.topology import assemble_topology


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

    def test_qm_and_full_system_use_the_same_state_and_map_generated_hydrogens(self):
        with TemporaryDirectory() as location:
            path = Path(location) / "glutamate.pdb"
            molecule = Chem.AddHs(Chem.MolFromSequence("AEA"), addResidueInfo=True)
            self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=91), 0)
            path.write_text(Chem.MolToPDBBlock(Chem.RemoveHs(molecule), flavor=2))
            for ph, expected in ((5.0, "GLH"), (7.0, "GLU")):
                with self.subTest(ph=ph), patch("uniprotff.protonation._predict_pka", return_value=({1: {"GLU": 6.2}}, [], {})):
                    cluster = build_cluster(path, chain_name="A", seqid="2", ph=ph)
                    site = next(row for row in cluster["components"] if row["residue"]["resname"] == "GLU")
                    self.assertEqual(site["protonation_rule"], expected)
                    self.assertEqual(site["protonation_decision"]["state"], expected)
                    ir = assemble_topology(path, cluster=cluster)
                    protonation = ir.provenance["protonation"]
                    self.assertEqual(next(row["state"] for row in protonation["sites"] if row["resname"] == "GLU"), expected)
                    self.assertEqual(protonation["matched_qm_microstates"], 1)
                    self.assertIn("HB1", {item["qm_name"] for item in protonation["renamed_generated_qm_hydrogens"]})
                    self.assertAlmostEqual(protonation["maximum_observed_atom_displacement_angstrom"], 0.0)
                    mapped = ir.cluster_atoms
                    native_bonds = {frozenset((a.index, b.index)) for a, b in ir.topology.bonds()}
                    for i, atom in enumerate(cluster["atoms"]):
                        if atom["role"] != "cap":
                            self.assertIn(i, mapped)
                            if atom["element"] == "H" and atom["source"] is None:
                                self.assertIn(frozenset((mapped[i], mapped[atom["parent_qm_index"]])), native_bonds)

    def test_ligand_pH_selects_carboxylate_and_preserves_a_deposited_proton(self):
        ccd = """data_XAA
_chem_comp.id XAA
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
XAA C1 C 0
XAA C2 C 0
XAA O1 O 0
XAA O2 O 0
XAA H2 H 0
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
XAA C1 C2 SING
XAA C2 O1 DOUB
XAA C2 O2 SING
XAA O2 H2 SING
"""
        def record(i, name, element, x, y):
            return f"HETATM{i:5d} {name:>4} XAA A   1    {x:8.3f}{y:8.3f}{0.:8.3f}  1.00 20.00          {element:>2}"
        rows = [
            record(1, "C1", "C", -1.50, 0), record(2, "C2", "C", 0, 0),
            record(3, "O1", "O", 0.64, 1.05), record(4, "O2", "O", 0.77, -1.10),
            record(5, "H2", "H", 1.72, -1.10),
        ]
        with TemporaryDirectory() as location:
            root = Path(location)
            (root / "ccd.cif").write_text(ccd)
            source = root / "ligand.pdb"
            for pH, observed, expected_charge in ((2.0, False, 0), (7.0, False, -1), (7.0, True, 0)):
                with self.subTest(pH=pH, observed=observed):
                    source.write_text("\n".join(rows[:5 if observed else 4] + ["END", ""]))
                    cluster = build_cluster(source, chain_name="A", seqid="1", ph=pH, ccd_path=root / "ccd.cif")
                    profile = cluster["components"][0]["ligand_microstate"]
                    selected, = [row for row in profile["candidates"] if row["selected"]]
                    self.assertEqual((cluster["charge"], selected["net_formal_charge_e"]), (expected_charge,) * 2)
                    if observed:
                        self.assertEqual(profile["status"], "structurally_constrained")
                        original, = [a for a in cluster["atoms"] if (a.get("source") or {}).get("atom") == "H2"]
                        self.assertEqual(original["position_angstrom"], (1.72, -1.1, 0.0))
                        self.assertEqual(cluster["atoms"][original["parent_qm_index"]]["name"], "O2")

    def test_ligand_metal_donor_and_protein_contact_rank_tautomer(self):
        from uniprotff.components import Component, TemplateAtom
        from uniprotff.microstates import ligand_microstates

        component = Component("IMD", "", None, {name: TemplateAtom(element) for name, element in (
            ("C1", "C"), ("N1", "N"), ("C2", "C"), ("N2", "N"), ("C3", "C"), ("H1", "H"),
        )}, (("C1", "N1", 1.5), ("N1", "C2", 1.5), ("C2", "N2", 1.5),
             ("N2", "C3", 1.5), ("C3", "C1", 1.5), ("N1", "H1", 1.0)), "test")
        _, report = ligand_microstates(
            component, ph=6.2, observed_h={}, observed_charge={}, fixed_reason=None,
            metals=[{"atom": "N1", "state_constraint": True, "metal": "Zn"}],
            polar=[{"atom": "N2", "partner_role": "acceptor", "partner_state": "ASP", "distance_angstrom": 2.8}],
        )
        selected, = [row for row in report["candidates"] if row["selected"]]
        self.assertEqual(selected["hydrogens_by_parent"]["N1"], 0)
        self.assertEqual(selected["hydrogens_by_parent"]["N2"], 1)
        self.assertEqual(selected["supported_coupled_contacts"], [0])
        self.assertTrue(any(row["excluded_by"] for row in report["candidates"] if not row["selected"]))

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
