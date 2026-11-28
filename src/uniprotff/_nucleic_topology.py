"""Select the released CHARMM templates for canonical nucleic acids."""

from __future__ import annotations

from itertools import groupby

import openmm as mm
from openmm import app
from openmm.app.internal import compiled


_DNA = {"DA": "ADE", "DC": "CYT", "DG": "GUA", "DT": "THY"}
_RNA = {"A": "ADE", "C": "CYT", "G": "GUA", "U": "URA"}
_BASES = {**_DNA, **_RNA}
_REQUIRED_PATCHES = {"DEOX_0", "DEO5TER", "5TER_0", "5PHO_0", "3TER_1"}


def _nucleotide(residue) -> bool:
    names = {atom.name for atom in residue.atoms()}
    return {"C1'", "C3'", "O3'"} <= names


def split_nucleic_chain_records(topology):
    """Give hydrogen placement a polymer boundary before same-chain water or ions."""
    chains = []
    needs_split = False
    for chain in topology.chains():
        groups = [list(residues) for _, residues in groupby(chain.residues(), key=_nucleotide)]
        needs_split |= len(groups) > 1
        chains.extend((chain.id, group) for group in groups)
    if not needs_split:
        return topology

    result = app.Topology()
    atoms = {}
    for chain_id, residues in chains:
        chain = result.addChain(chain_id)
        for residue in residues:
            target = result.addResidue(residue.name, chain, residue.id, residue.insertionCode)
            for atom in residue.atoms():
                atoms[atom.index] = result.addAtom(atom.name, atom.element, target, atom.id, atom.formalCharge)
    for bond in topology.bonds():
        first, second = bond
        result.addBond(atoms[first.index], atoms[second.index], bond.type, bond.order)
    result.setPeriodicBoxVectors(topology.getPeriodicBoxVectors())
    return result


def relax_added_nucleic_hydrogens(modeller, forcefield, is_added) -> int:
    """Optimize added polymer hydrogens while retaining all observed coordinates."""
    residues = list(modeller.topology.residues())
    nucleotide = {
        residue.index for residue in residues
        if residue.name in _BASES and any(atom.name == "C1'" for atom in residue.atoms())
    }
    if not nucleotide:
        return 0
    peptide = {
        residue.index for residue in residues
        if {"N", "CA", "C", "O"} <= {atom.name for atom in residue.atoms()}
    }
    mobile = {
        atom.index for residue in residues if residue.index in nucleotide or residue.index in peptide
        for atom in residue.atoms() if atom.element == app.element.hydrogen and is_added(atom)
    }
    if not mobile:
        return 0

    native = forcefield.createSystem(modeller.topology, nonbondedMethod=app.NoCutoff, rigidWater=False)
    for index in range(native.getNumParticles()):
        if index not in mobile:
            native.setParticleMass(index, 0.0)
    integrator = mm.VerletIntegrator(0.001)
    context = mm.Context(native, integrator, mm.Platform.getPlatformByName("CPU"), {"Threads": "1"})
    try:
        context.setPositions(modeller.positions)
        context.computeVirtualSites()
        mm.LocalEnergyMinimizer.minimize(context, maxIterations=125)
        optimized = context.getState(getPositions=True).getPositions()
        for index in mobile:
            modeller.positions[index] = optimized[index]
    finally:
        del context, integrator
    return len(mobile)


def register_charmm_nucleic_templates(forcefield) -> None:
    """Prefer native canonical templates when distinct CHARMM patches match one graph."""
    if not set(_BASES.values()) <= forcefield._templates.keys():
        return
    if not _REQUIRED_PATCHES <= forcefield._patches.keys():
        return
    selected = {}

    def matcher(ff, residue, neighbors, ignore_external_bonds, ignore_extra_particles):
        base = _BASES.get(residue.name)
        if base is None:
            return None
        atoms = {atom.name: atom.index for atom in residue.atoms()}
        if "C1'" not in atoms:
            return None
        members = set(atoms.values())
        phosphate, oxygen3 = atoms.get("P"), atoms.get("O3'")
        five_prime = phosphate is None or not set(neighbors[phosphate]) - members
        three_prime = oxygen3 is not None and not set(neighbors[oxygen3]) - members
        deoxy = residue.name in _DNA
        patches = []
        if deoxy and five_prime and phosphate is None:
            patches.append("DEO5TER")
        else:
            if deoxy:
                patches.append("DEOX_0")
            if five_prime:
                patches.append("5TER_0" if phosphate is None else "5PHO_0")
        if three_prime:
            patches.append("3TER_1")

        key = base, tuple(patches)
        if key not in selected:
            template = ff._templates[base]
            for patch in patches:
                template, = ff._patches[patch].createPatchedTemplates([template])
            if "5PHO_0" in patches:
                # A 5' monophosphate retains P but has no preceding O3' partner.
                for index in tuple(template.externalBonds):
                    if template.atoms[index].name == "P":
                        template.externalBonds.remove(index)
                        template.atoms[index].externalBonds -= 1
            selected[key] = template
        template = selected[key]
        mapping = compiled.matchResidueToTemplate(
            residue, template, neighbors, ignore_external_bonds, ignore_extra_particles,
        )
        return template if mapping is not None else None

    forcefield.registerTemplateMatcher(matcher)
