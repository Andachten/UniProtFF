"""Local heavy-atom completion refinement with a fixed experimental environment."""

from functools import lru_cache
import random

import gemmi
import numpy as np
import openmm
from openmm import app, unit
from scipy.spatial import cKDTree

from ..preparation import _terminal_oxt
from .geometry import _external_mask, _radii
from .stereochemistry import centers, orient_alpha_sidechain
from .structures import BACKBONE


@lru_cache(maxsize=1)
def _forcefield():
    return app.ForceField("amber19/protein.ff19SB.xml")


def _terminus(points, *, carboxylate=False):
    residue = [(name, name[0], xyz) for name, xyz in zip(BACKBONE, points, strict=True)]
    if carboxylate:
        atoms = []
        for name, _, xyz in residue:
            atom = gemmi.Atom()
            atom.name, atom.pos = name, gemmi.Position(*xyz)
            atoms.append(atom)
        residue.append(("OXT", "O", _terminal_oxt(atoms)))
    return residue


def relax_fragment(atoms, left, right, environment, identities, gap, seed):
    """Refine the new segment with ff19SB while freezing both experimental flanks."""
    residues = [_terminus(left), *map(orient_alpha_sidechain, atoms), _terminus(right, carboxylate=True)]
    names = ["GLY", *(slot.name for slot in gap.slots), "GLY"]
    topology = app.Topology()
    chain = topology.addChain()
    points = []
    originals = {}
    generated = []
    for i, (name, entries) in enumerate(zip(names, residues, strict=True)):
        residue = topology.addResidue(name, chain)
        for atom, element, xyz in entries:
            topology.addAtom(atom, app.Element.getBySymbol(element.title()), residue)
            points.append(xyz)
            originals[(i, atom)] = xyz
            if 0 < i < len(names) - 1:
                generated.append((i - 1, atom, element))
    topology.createStandardBonds()
    modeller = app.Modeller(topology, unit.Quantity(np.array(points), unit.angstrom))
    forcefield = _forcefield()
    platform = openmm.Platform.getPlatformByName("Reference")
    # OpenMM's initial H placement uses Python random. Restore the caller's state.
    state = random.getstate()
    try:
        random.seed(seed)
        modeller.addHydrogens(forcefield, platform=platform)
    finally:
        random.setstate(state)
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.NoCutoff,
                                     constraints=None, removeCMMotion=False)
    tether = openmm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    for name in ("k", "x0", "y0", "z0"):
        tether.addPerParticleParameter(name)
    movable, indices = [], {}
    for atom in modeller.topology.atoms():
        i = atom.residue.index
        indices[i, atom.name] = atom.index
        if i in {0, len(names) - 1}:
            system.setParticleMass(atom.index, 0.0)
        elif atom.element != app.element.hydrogen:
            xyz = np.asarray(originals[(i, atom.name)]) * 0.1  # angstrom to nm
            tether.addParticle(atom.index, [1700.0 if atom.name in BACKBONE else 120.0, *xyz])
            movable.append(atom.index)
    system.addForce(tether)
    peptide_planes = openmm.PeriodicTorsionForce()
    for i in range(len(residues) - 1):
        peptide_planes.addTorsion(indices[i, "CA"], indices[i, "C"], indices[i + 1, "N"],
                                  indices[i + 1, "CA"], 1, 0.0, 100.0)
    system.addForce(peptide_planes)
    stereocenters = openmm.CustomCompoundBondForce(
        4,
        "8e7*max(0,0.0017-hand*vol)^2;"
        "vol=(x1-x2)*((y3-y2)*(z4-z2)-(z3-z2)*(y4-y2))"
        "+(y1-y2)*((z3-z2)*(x4-x2)-(x3-x2)*(z4-z2))"
        "+(z1-z2)*((x3-x2)*(y4-y2)-(y3-y2)*(x4-x2))",
    )
    stereocenters.addPerBondParameter("hand")
    for i, name in enumerate(names[1:-1], start=1):
        for atoms_at_center, orientation in centers(name):
            stereocenters.addBond([indices[i, a] for a in atoms_at_center], [orientation])
    system.addForce(stereocenters)

    # Flanking peptide interactions are already included in ff19SB. Other
    # deposited atoms are represented by fixed short-range repulsion sites.
    left_id, right_id = (gap.chain, str(gap.start)), (gap.chain, str(gap.stop + 1))
    ext = [i for i, (ch, res, atom, _) in enumerate(identities)
           if (ch, res) not in {left_id, right_id} or atom not in BACKBONE]
    if ext:
        surroundings = np.asarray(environment)[ext]
        nearby = cKDTree(surroundings)
        initial = np.array([originals[(i + 1, atom)] for i, atom, _ in generated])
        repulsion = openmm.CustomCompoundBondForce(
            1, "25000*step(rmin-r)*(rmin-r)^2; r=pointdistance(x1,y1,z1,xp,yp,zp)"
        )
        for name in ("xp", "yp", "zp", "rmin"):
            repulsion.addPerBondParameter(name)
        for i, candidates in enumerate(nearby.query_ball_point(initial, 6.5)):
            if not candidates:
                continue
            local = [identities[ext[j]] for j in candidates]
            valid = _external_mask(generated, local, left_id, right_id)[i]
            radii = _radii([row[3] for row in local]) + _radii([generated[i][-1]])[0]
            for j, radius in zip(np.array(candidates)[valid], radii[valid], strict=True):
                repulsion.addBond([movable[i]], [*(0.1 * surroundings[j]), (radius - 0.57) * 0.1])
        system.addForce(repulsion)

    integrator = openmm.VerletIntegrator(0.001)
    context = openmm.Context(system, integrator, platform)
    context.setPositions(modeller.positions)
    openmm.LocalEnergyMinimizer.minimize(context, tolerance=8.0, maxIterations=350)
    snapshot = context.getState(positions=True, energy=True)
    if not np.isfinite(snapshot.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)):
        raise RuntimeError("nonfinite local ff19SB gap minimization")
    coordinates = snapshot.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    placed = dict(zip(((i, atom) for i, atom, _ in generated), coordinates[movable], strict=True))
    return [[(name, element, placed[(i, name)]) for name, element, _ in entries]
            for i, entries in enumerate(atoms)]
