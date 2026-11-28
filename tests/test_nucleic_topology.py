"""Targeted regressions for native nucleic-acid topology and hydrogen placement."""

import unittest

import openmm as mm
from openmm import app, unit

from uniprotff._nucleic_topology import (
    register_charmm_nucleic_templates,
    relax_added_nucleic_hydrogens,
    split_nucleic_chain_records,
)


class NucleicTopologyTests(unittest.TestCase):
    def test_monophosphate_keeps_native_charge_and_has_no_preceding_sugar_bond(self):
        forcefield = app.ForceField('charmm36_2024.xml')
        topology = app.Topology()
        chain = topology.addChain('A')
        site_atoms = []
        for patch in ('5PHO_0','3TER_1'):
            template, = forcefield._patches[patch].createPatchedTemplates([forcefield._templates['GUA']])
            residue = topology.addResidue('G',chain)
            atoms = [topology.addAtom(atom.name,atom.element,residue) for atom in template.atoms]
            for a,b in template.bonds:
                topology.addBond(atoms[a],atoms[b])
            site_atoms.append({atom.name:atom for atom in atoms})
        topology.addBond(site_atoms[0]["O3'"],site_atoms[1]['P'])
        register_charmm_nucleic_templates(forcefield)
        assigned = forcefield.getMatchingTemplates(topology)
        self.assertEqual([template.name for template in assigned],['GUA-5PHO_0','GUA-3TER_1'])
        self.assertAlmostEqual(sum(atom.parameters['charge'] for template in assigned for atom in template.atoms),-2.0)

    def test_cofactor_after_nucleotide_does_not_hide_polymer_end(self):
        input_topology = app.Topology()
        chain = input_topology.addChain('D')
        dna = input_topology.addResidue('DG',chain,'15')
        carbon1 = input_topology.addAtom("C1'",app.element.carbon,dna,'carbon1')
        carbon3 = input_topology.addAtom("C3'",app.element.carbon,dna,'carbon3')
        oxygen3 = input_topology.addAtom("O3'",app.element.oxygen,dna,'oxygen3')
        input_topology.addBond(carbon3,oxygen3)
        metal = input_topology.addResidue('K',chain,'101')
        input_topology.addAtom('K',app.element.potassium,metal,'deposited-ion')
        result = split_nucleic_chain_records(input_topology)
        self.assertEqual([([r.name for r in ch.residues()],ch.id) for ch in result.chains()],
                         [(['DG'],'D'),(['K'],'D')])
        self.assertEqual([a.id for a in result.atoms()],[a.id for a in input_topology.atoms()])
        self.assertEqual([(a.index,b.index) for a,b in result.bonds()],[(carbon3.index,oxygen3.index)])
        self.assertEqual(carbon1.index,0)

    def test_canonical_thymidine_uses_exact_charmm_deoxy_patches(self):
        forcefield = app.ForceField('charmm36_2024.xml')
        topology = app.Topology()
        chain = topology.addChain('A')
        earlier = None
        for patches in [('DEO5TER',), ('DEOX_0',), ('DEOX_0','3TER_1')]:
            template = forcefield._templates['THY']
            for patch in patches:
                template, = forcefield._patches[patch].createPatchedTemplates([template])
            residue = topology.addResidue('DT', chain)
            atoms = [topology.addAtom(a.name, a.element, residue) for a in template.atoms]
            for first, second in template.bonds:
                topology.addBond(atoms[first], atoms[second])
            named = {atom.name: atom for atom in atoms}
            if earlier is not None:
                topology.addBond(earlier, named['P'])
            earlier = named["O3'"]

        register_charmm_nucleic_templates(forcefield)
        assigned = [row.name for row in forcefield.getMatchingTemplates(topology)]
        self.assertEqual(assigned, ['THY-DEO5TER','THY-DEOX_0','THY-DEOX_0-3TER_1'])
        system = forcefield.createSystem(topology)
        electrostatic = next(force for force in system.getForces() if isinstance(force, mm.NonbondedForce))
        total = sum(electrostatic.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                    for i in range(system.getNumParticles()))
        self.assertAlmostEqual(total, -2.0)

    def test_family_relaxation_preserves_deposited_atoms(self):
        topology = app.Topology()
        residue = topology.addResidue('G', topology.addChain('A'))
        carbon = topology.addAtom("C1'", app.element.carbon, residue)
        added = topology.addAtom("H1'", app.element.hydrogen, residue)
        observed = topology.addAtom("H2'", app.element.hydrogen, residue)
        topology.addBond(carbon, added)
        topology.addBond(carbon, observed)
        start = [mm.Vec3(0,0,0), mm.Vec3(0.2,0,0), mm.Vec3(0,0.2,0)] * unit.nanometer
        model = app.Modeller(topology, start)

        class TypedBondForceField:
            def createSystem(self, topology, **kwargs):
                system = mm.System()
                for atom in topology.atoms():
                    system.addParticle(atom.element.mass)
                bonds = mm.HarmonicBondForce()
                bonds.addBond(0,1,0.1,1000.0)
                bonds.addBond(0,2,0.1,1000.0)
                system.addForce(bonds)
                return system

        count = relax_added_nucleic_hydrogens(model, TypedBondForceField(), lambda atom: atom.name == "H1'")
        xyz = model.positions.value_in_unit(unit.nanometer)
        self.assertEqual(count, 1)
        self.assertAlmostEqual(abs(xyz[1].x), 0.1, places=5)
        self.assertEqual(xyz[0], mm.Vec3(0,0,0))
        self.assertEqual(xyz[2], mm.Vec3(0,0.2,0))
