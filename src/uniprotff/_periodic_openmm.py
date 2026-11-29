"""OpenMM periodic parity evaluation and mass-weighted constraint projection."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import openmm as mm
from openmm import unit

from ._topology_openmm import pair
from .energy_parity import GROUPS, _force_group, _split_harmonic_bonds, _split_nonbonded
from .production_hamiltonian import configure_openmm_charmm

FRAME_SIGMA_NM = 0.001
FRAME_SEED = 2026


def periodic_openmm(system, topology, family, box, cutoff, alpha, grid):
    """Keep the native bonded and CHARMM LJ definitions in the matched PME calculation."""
    system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    if family == "charmm36m":
        configure_openmm_charmm(system, box * unit.nanometer)
    urey = {pair(*term["atoms"]) for term in topology.get("urey_bradleys", [])}
    if urey & {pair(*term["atoms"]) for term in topology.get("bonds", [])}:
        raise ValueError("overlapping covalent and Urey–Bradley distance terms in periodic parity")
    for index in reversed(range(system.getNumForces())):
        force = system.getForce(index)
        if isinstance(force, mm.CMMotionRemover) or (
            isinstance(force, mm.CustomTorsionForce) and not force.getNumTorsions()
        ):
            system.removeForce(index)
        elif isinstance(force, mm.HarmonicBondForce):
            _split_harmonic_bonds(system, force, urey, periodic=True)
            system.removeForce(index)
        elif isinstance(force, mm.NonbondedForce):
            if (force.getNonbondedMethod() != mm.NonbondedForce.PME
                    or force.getNumParticleParameterOffsets() or force.getNumExceptionParameterOffsets()):
                raise ValueError("periodic parity requires a fixed additive OpenMM PME force")
            force.setCutoffDistance(cutoff * unit.nanometer)
            force.setPMEParameters(alpha, *grid)
            _split_nonbonded(system, force, periodic=True)
            system.removeForce(index)
        else:
            group = _force_group(force)
            if group is None:
                raise ValueError(f"unsupported periodic OpenMM force {force.getName()}")
            force.setForceGroup(GROUPS.index(group))
    return system


def evaluate_openmm(system, reference, box, *, frames=None):
    """Project one reference and two reproducibly displaced configurations once."""
    integrator = mm.VerletIntegrator(0.002)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPeriodicBoxVectors(*(mm.Vec3(*row) for row in box))
    result, evaluated, forces = [], [], []
    if frames is None:
        shift = np.random.default_rng(FRAME_SEED).normal(scale=FRAME_SIGMA_NM, size=reference.shape)
        inputs = (reference, reference + shift, reference - shift)
    else:
        inputs = frames
    for coordinates in inputs:
        context.setPositions(coordinates)
        if frames is None:
            context.applyConstraints(1e-8)
            context.computeVirtualSites()
        state = context.getState(positions=True, energy=True, forces=True)
        evaluated.append(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        forces.append(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
        groups = {group: context.getState(energy=True, groups={index}).getPotentialEnergy().value_in_unit(
                    unit.kilojoule_per_mole) for index, group in enumerate(GROUPS)}
        groups["total"] = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        result.append(groups)
    return result, np.asarray(forces), np.asarray(evaluated)


def constraint_groups(system):
    """Group coupled constraints into their molecular components."""
    neighbors = defaultdict(set)
    edges = []
    for i in range(system.getNumConstraints()):
        a, b, _ = system.getConstraintParameters(i)
        neighbors[a].add(b)
        neighbors[b].add(a)
        edges.append((a, b))
    groups, group_id = [], {}
    for first in sorted(neighbors):
        if first in group_id:
            continue
        pending = [first]
        group_id[first] = len(groups)
        for atom in pending:
            for neighbor in sorted(neighbors[atom]):
                if neighbor not in group_id:
                    group_id[neighbor] = len(groups)
                    pending.append(neighbor)
        groups.append((sorted(pending), []))
    for a, b in edges:
        groups[group_id[a]][1].append((a, b))
    return groups


def tangent_forces(forces, coordinates, masses, groups):
    """Project parent-atom forces into the common holonomic constraint tangent.

    Compare positions on the constrained manifold. Native extensions of a rigid
    off-center site can disagree along its forbidden bond/angle degrees of freedom.
    """
    result = np.array(forces, copy=True)
    for atoms, edges in groups:
        indices = {atom: i for i, atom in enumerate(atoms)}
        inverse_mass = np.repeat(1 / masses[atoms], 3)
        if not np.isfinite(inverse_mass).all():
            raise ValueError("production constraint references a massless particle")
        gradients = np.zeros((len(edges), len(atoms), 3))
        for row, (first, second) in enumerate(edges):
            delta = coordinates[first] - coordinates[second]
            gradients[row, indices[first]] = delta
            gradients[row, indices[second]] = -delta
        gradients = gradients.reshape(len(edges), -1)
        mass_weighted = gradients * inverse_mass
        original = result[:, atoms, :].reshape(len(result), -1)
        multiplier = np.linalg.solve(mass_weighted @ gradients.T, mass_weighted @ original.T)
        result[:, atoms, :] = (original - (gradients.T @ multiplier).T).reshape(len(result), len(atoms), 3)
    return result
