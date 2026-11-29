"""Adapt already parameterized Amber systems to UniProtFF's validated topology IR."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app, unit
import parmed

from ._topology_openmm import nonbonded_force, parmed_structure, particle_parameters
from .storage import digest_file
from .topology import TopologyIR


def _constraints(system: mm.System) -> dict[tuple[int, int], float]:
    distances = {}
    for index in range(system.getNumConstraints()):
        first, second, length = system.getConstraintParameters(index)
        distances[tuple(sorted((first, second)))] = length.value_in_unit(unit.nanometer)
    return distances


def _opc_reference():
    topology = app.Topology()
    residue = topology.addResidue("HOH", topology.addChain())
    oxygen = topology.addAtom("O", app.element.oxygen, residue)
    hydrogens = [topology.addAtom(name, app.element.hydrogen, residue) for name in ("H1", "H2")]
    for hydrogen in hydrogens:
        topology.addBond(oxygen, hydrogen)
    topology.addAtom("M", None, residue)
    reference = app.ForceField("amber19/opc.xml").createSystem(topology, rigidWater=True, flexibleConstraints=True)
    site = reference.getVirtualSite(3)
    weights = [site.getWeight(i) for i in range(3)]
    return np.asarray(particle_parameters(reference)), weights, _constraints(reference)


def _verify_opc(topology: app.Topology, system: mm.System, *, restore_charge_precision: bool = False) -> dict:
    reference, expected_weights, expected_constraints = _opc_reference()
    constrained = _constraints(system)
    particle = np.asarray(particle_parameters(system))
    waters = 0
    water_charge_offset = 0.0
    force = nonbonded_force(system) if restore_charge_precision else None
    for residue in topology.residues():
        if residue.name not in {"HOH", "WAT", "SOL"}:
            continue
        roles = {"O": [], "H": [], "M": []}
        for atom in residue.atoms():
            if atom.element is None and not system.isVirtualSite(atom.index):
                raise ValueError(f"{residue.name} {residue.id} contains an untyped solvent atom")
            key = "M" if system.isVirtualSite(atom.index) else atom.element.symbol
            if key not in roles:
                raise ValueError(f"{residue.name} {residue.id} has an unexpected solvent atom {atom.name}")
            roles[key].append(atom.index)
        if [len(value) for value in roles.values()] != [1, 2, 1]:
            raise ValueError(f"{residue.name} {residue.id} does not have the four OPC sites")
        ordered = [index for indices in roles.values() for index in indices]
        if not np.allclose(particle[ordered], reference, rtol=1e-5, atol=1e-6):
            raise ValueError(f"{residue.name} {residue.id} has nonbonded parameters different from OPC")
        virtual = system.getVirtualSite(ordered[3])
        if not isinstance(virtual, mm.ThreeParticleAverageSite):
            raise ValueError("OPC requires a three-parent positional virtual site")
        weights = [virtual.getWeight(i) for i in range(3)]
        if virtual.getParticle(0) != ordered[0] or {virtual.getParticle(1), virtual.getParticle(2)} != set(ordered[1:3]):
            raise ValueError("OPC virtual site must refer to the oxygen and both hydrogens of its own water")
        if not np.allclose(weights, expected_weights, rtol=1e-5, atol=1e-6):
            raise ValueError(f"OPC virtual-site weights differ from the reference: {weights}")
        for (first, second), length in expected_constraints.items():
            pair = tuple(sorted((ordered[first], ordered[second])))
            if pair not in constrained or not np.isclose(constrained[pair], length, rtol=0, atol=1e-6):
                raise ValueError(f"{residue.name} {residue.id} has bond constraints different from OPC")
        if force is not None:
            # Amber stores charges scaled by its electrostatic conversion.
            # Restore exact OPC charges before reporting or balancing the
            # solute so tiny per-water errors do not accumulate in a large box.
            for index, canonical in zip(ordered, reference[:, 0], strict=True):
                original, sigma, epsilon = force.getParticleParameters(index)
                water_charge_offset += float(canonical) - original.value_in_unit(unit.elementary_charge)
                force.setParticleParameters(index, float(canonical), sigma, epsilon)
        waters += 1
    report = {"water_model": "OPC", "water_molecules": waters}
    if restore_charge_precision and waters:
        report["opc_charge_roundoff_e"] = water_charge_offset
    return report


def _balance_charge_roundoff(system: mm.System, topology: app.Topology, target_charge: int) -> dict:
    charges = [charge for charge, _, _ in particle_parameters(system)]
    difference = target_charge - sum(charges)
    if abs(difference) > 2e-4:
        raise ValueError(f"Amber net charge differs by {difference:.6g} e, beyond stored decimal precision")
    if abs(difference) < 1e-10:
        return {}
    sites = {
        atom.index for residue in topology.residues()
        if residue.name not in {"HOH", "WAT", "SOL"} and len(list(residue.atoms())) > 1
        for atom in residue.atoms() if not system.isVirtualSite(atom.index)
    }
    if not sites:
        raise ValueError("the topology has no solute atoms eligible for charge roundoff correction")
    change = difference / len(sites)
    force = nonbonded_force(system)
    updated = [charge + change if i in sites else charge for i, charge in enumerate(charges)]
    for index in sites:
        _, sigma, epsilon = force.getParticleParameters(index)
        force.setParticleParameters(index, updated[index], sigma, epsilon)
    for index in range(force.getNumExceptions()):
        first, second, product, sigma, epsilon = force.getExceptionParameters(index)
        if (first in sites or second in sites) and product.value_in_unit(unit.elementary_charge**2) != 0:
            scale = updated[first] * updated[second] / (charges[first] * charges[second])
            force.setExceptionParameters(index, first, second, product * scale, sigma, epsilon)
    return {
        "target_charge_e": target_charge, "original_charge_e": target_charge - difference,
        "solute_atoms": len(sites), "delta_per_solute_atom_e": change,
    }


def _normalize_zero_torsions(system: mm.System) -> int:
    """Represent LEaP's zero-periodicity, zero-energy records in OpenMM."""
    normalized = 0
    for force in system.getForces():
        if not isinstance(force, mm.PeriodicTorsionForce):
            continue
        for index in range(force.getNumTorsions()):
            first, second, third, fourth, periodicity, phase, amplitude = force.getTorsionParameters(index)
            if periodicity > 0:
                continue
            if periodicity != 0 or amplitude.value_in_unit(unit.kilojoule_per_mole) != 0:
                raise ValueError("Amber uses a nonpositive periodicity in an energetic torsion")
            # The atom indices and native nonbonded exceptions stay unchanged.
            force.setTorsionParameters(index, first, second, third, fourth, 1, phase, amplitude)
            normalized += 1
    return normalized


def read_amber_opc(
    parmtop: Path, coordinates: Path, *, cutoff_nm: float = 1.0, target_charge: int | None = None,
) -> TopologyIR:
    """Read the complete native topology and validate any present water as Amber OPC."""
    parmtop, coordinates = parmtop.resolve(strict=True), coordinates.resolve(strict=True)
    typed = parmed.load_file(str(parmtop))
    if not isinstance(typed, parmed.amber.AmberParm) or isinstance(typed, parmed.amber.ChamberParm):
        raise ValueError("provide an Amber native, non-CHAMBER topology")
    if any(typed.parm_data.get("LENNARD_JONES_CCOEF", ())):
        raise ValueError("the portable native importer needs a 12–6 topology without active 12–6–4 coefficients")
    parameter = app.AmberPrmtopFile(str(parmtop))
    coordinate = app.AmberInpcrdFile(str(coordinates))
    topology = parameter.topology
    if len(coordinate.positions) != topology.getNumAtoms() or len(typed.atoms) != topology.getNumAtoms():
        raise ValueError("Amber parameter and coordinate atom counts differ")
    box = coordinate.boxVectors
    if box is not None:
        topology.setPeriodicBoxVectors(box)
    system = parameter.createSystem(
        nonbondedMethod=app.PME if box is not None else app.NoCutoff,
        nonbondedCutoff=cutoff_nm * unit.nanometer, rigidWater=True, flexibleConstraints=True,
    )
    zero_torsions = _normalize_zero_torsions(system)
    water = _verify_opc(topology, system, restore_charge_precision=target_charge is not None)
    charge_roundoff = _balance_charge_roundoff(system, topology, target_charge) if target_charge is not None else {}
    model = app.Modeller(topology, coordinate.positions)
    model.delete([pair for pair in topology.bonds() if any(system.isVirtualSite(atom.index) for atom in pair)])
    types = [atom.type for atom in typed.atoms]
    residue_names = [residue.name for residue in model.topology.residues()]
    atoms = {
        atom.index: {"chain": atom.residue.chain.id, "residue": atom.residue.id,
                     "resname": atom.residue.name, "atom": atom.name, "model_atom_index": atom.index + 1}
        for atom in model.topology.atoms()
    }
    provenance = {
        **water, "charge_roundoff": charge_roundoff, "source": str(coordinates), "model": 1, "forcefield_xml": str(parmtop),
        "native_format": "Amber prmtop/inpcrd",
        "inputs_sha256": {str(path): digest_file(path) for path in (parmtop, coordinates)},
    }
    if zero_torsions:
        provenance["zero_energy_amber_torsions_normalized"] = zero_torsions
    structure = parmed_structure(model.topology, system, model.positions, types, set())
    return TopologyIR(
        model.topology, system, model.positions, structure, "amber19sb", types,
        residue_names, atoms, {}, [], provenance, [],
    )


def prepare_native_cmap_export(ir: TopologyIR) -> None:
    """Give native Amber CMAP sites unambiguous GROMACS atom-type contexts."""
    contextual_types = ir.reference_types.copy()
    for term in ir.structure.cmaps:
        for index in range(1, 6):
            atom = getattr(term, f"atom{index}")
            contextual_types[atom.idx] = f"{atom.type}:{atom.residue.idx}"
    ir.structure = parmed_structure(ir.topology, ir.system, ir.positions, contextual_types, set())
