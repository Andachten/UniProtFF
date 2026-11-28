"""OpenMM parameter application and the ParmEd conversion boundary."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, sqrt

import numpy as np
import openmm as mm
import parmed
from openmm import unit


KJ = unit.kilojoule_per_mole
NM = unit.nanometer
CHARGE = unit.elementary_charge
KCAL_TO_KJ = 4.184
SIGMA_TO_RMIN = 2 ** (1 / 6)


def pair(first: int, second: int) -> tuple[int, int]:
    return (min(first, second), max(first, second))


def canonical(indices: tuple[int, ...]) -> tuple[int, ...]:
    return min(indices, indices[::-1])


def nonbonded_force(system: mm.System) -> mm.NonbondedForce:
    forces = [force for force in system.getForces() if isinstance(force, mm.NonbondedForce)]
    if len(forces) != 1:
        raise ValueError("the unified additive topology requires one OpenMM NonbondedForce")
    return forces[0]


@dataclass
class CharmmLennardJones:
    """The tabulated CHARMM Lennard-Jones expression in native OpenMM units."""

    types: list[int]
    a: np.ndarray
    b: np.ndarray
    pairs14: dict[tuple[int, int], tuple[float, float]]
    force_indices: list[int]

    def pair_parameters(self, first: int, second: int) -> tuple[float, float]:
        a = float(self.a[first, second])
        b = float(self.b[first, second])
        if a == b == 0:
            return 0.1, 0.0
        if a <= 0 or b <= 0:
            raise ValueError("the CHARMM coefficient table contains a non-12/6 interaction")
        return (a / b) ** (1 / 6), b * b / (4 * a)

    def particle(self, index: int) -> tuple[float, float]:
        atomtype = self.types[index]
        return self.pair_parameters(atomtype, atomtype)


def read_charmm_lj(system: mm.System) -> CharmmLennardJones | None:
    tables: list[int] = []
    pair_forces: list[int] = []
    for index, force in enumerate(system.getForces()):
        if isinstance(force, mm.CustomNonbondedForce) and force.getName() == "LennardJones":
            tables.append(index)
        if isinstance(force, mm.CustomBondForce) and force.getName() == "LennardJones14":
            pair_forces.append(index)
    if not tables and not pair_forces:
        return None
    if len(tables) != 1 or len(pair_forces) > 1:
        raise ValueError("unsupported number of CHARMM Lennard-Jones force tables")

    lj = system.getForce(tables[0])
    expression = "".join(lj.getEnergyFunction().split()).rstrip(";")
    if expression != "acoef(type1,type2)/r^12-bcoef(type1,type2)/r^6":
        raise ValueError("unsupported CHARMM Lennard-Jones expression")
    arrays = {}
    for index in range(lj.getNumTabulatedFunctions()):
        name = lj.getTabulatedFunctionName(index)
        width, height, coefficients = lj.getTabulatedFunction(index).getFunctionParameters()
        if width != height:
            raise ValueError("the CHARMM Lennard-Jones table must be square")
        arrays[name] = np.asarray(coefficients, dtype=float).reshape(width, height)
    if set(arrays) != {"acoef", "bcoef"} or arrays["acoef"].shape != arrays["bcoef"].shape:
        raise ValueError("unsupported CHARMM Lennard-Jones table layout")

    pairs14 = {}
    if pair_forces:
        lj14 = system.getForce(pair_forces[0])
        expression = "".join(lj14.getEnergyFunction().split())
        coefficient, separator, remainder = expression.partition("*")
        names = [lj14.getPerBondParameterName(index) for index in range(lj14.getNumPerBondParameters())]
        if not separator or remainder != "epsilon*((sigma/r)^12-(sigma/r)^6)" or names != ["sigma", "epsilon"]:
            raise ValueError("unsupported CHARMM 1–4 Lennard-Jones expression")
        scale = float(coefficient) / 4
        for index in range(lj14.getNumBonds()):
            first, second, (sigma, epsilon) = lj14.getBondParameters(index)
            pairs14[pair(first, second)] = (sigma, scale * epsilon)
    types = [int(lj.getParticleParameters(index)[0]) for index in range(lj.getNumParticles())]
    return CharmmLennardJones(types, arrays["acoef"], arrays["bcoef"], pairs14, tables + pair_forces)


def particle_parameters(system: mm.System) -> list[tuple[float, float, float]]:
    force = nonbonded_force(system)
    lj = read_charmm_lj(system)
    parameters = []
    for index in range(force.getNumParticles()):
        charge, sigma, epsilon = force.getParticleParameters(index)
        sigma_nm, epsilon_kj = lj.particle(index) if lj else (sigma.value_in_unit(NM), epsilon.value_in_unit(KJ))
        parameters.append((charge.value_in_unit(CHARGE), sigma_nm, epsilon_kj))
    return parameters


def exception_parameters(system: mm.System) -> dict[tuple[int, int], tuple[float, float, float]]:
    force = nonbonded_force(system)
    lj = read_charmm_lj(system)
    exceptions = {}
    for index in range(force.getNumExceptions()):
        first, second, qprod, sigma, epsilon = force.getExceptionParameters(index)
        key = pair(first, second)
        sigma_nm, epsilon_kj = (
            lj.pairs14.get(key, (sigma.value_in_unit(NM), epsilon.value_in_unit(KJ)))
            if lj else (sigma.value_in_unit(NM), epsilon.value_in_unit(KJ))
        )
        exceptions[key] = (qprod.value_in_unit(CHARGE**2), sigma_nm, epsilon_kj)
    if lj and set(lj.pairs14) - exceptions.keys():
        raise ValueError("CHARMM 1–4 Lennard-Jones terms lack corresponding electrostatic exclusions")
    return exceptions


def _override_atom_parameters(
    system: mm.System, topology, charges: dict[int, float], lj_changes: dict[int, dict], forcefield: str
) -> None:
    if not charges and not lj_changes:
        return
    force = nonbonded_force(system)
    charmm_lj = read_charmm_lj(system)
    original = particle_parameters(system)
    updated = list(original)
    supplied14 = {}
    for index in charges.keys() | lj_changes.keys():
        old_charge, old_sigma, old_epsilon = original[index]
        patch = lj_changes.get(index, {})
        sigma = float(patch["sigma_angstrom"]) / 10 if "sigma_angstrom" in patch else old_sigma
        epsilon = float(patch["epsilon_kcal_mol"]) * KCAL_TO_KJ if "epsilon_kcal_mol" in patch else old_epsilon
        if sigma <= 0 or epsilon < 0 or not np.isfinite((sigma, epsilon)).all():
            raise ValueError(f"invalid fitted Lennard-Jones parameters for atom {index}")
        if charmm_lj and not (
            isclose(sigma, old_sigma, rel_tol=1e-7, abs_tol=1e-9)
            and isclose(epsilon, old_epsilon, rel_tol=1e-7, abs_tol=1e-9)
        ):
            raise ValueError("CHARMM Lennard-Jones patches must match the typed CGenFF/template values")
        special = {}
        for field, ordinary, conversion in (("sigma_14_angstrom", old_sigma, 0.1), ("epsilon_14_kcal_mol", old_epsilon, KCAL_TO_KJ)):
            if field not in patch:
                continue
            requested = float(patch[field]) * conversion
            if not np.isfinite(requested) or requested < 0 or (field == "sigma_14_angstrom" and requested == 0):
                raise ValueError(f"invalid CHARMM 1–4 Lennard-Jones value for atom {index}")
            if not charmm_lj and not isclose(requested, ordinary, rel_tol=1e-7, abs_tol=1e-9):
                raise ValueError("distinct fitted 1–4 Lennard-Jones values require a matching typed template")
            special[field] = requested
        if special:
            supplied14[index] = special
        updated[index] = (charges.get(index, old_charge), sigma, epsilon)
        charge_value, sigma_value, epsilon_value = updated[index]
        if not np.isfinite(charge_value):
            raise ValueError(f"invalid fitted charge for atom {index}")
        if charmm_lj:
            _, unit_sigma, unit_epsilon = force.getParticleParameters(index)
            force.setParticleParameters(index, charge_value, unit_sigma, unit_epsilon)
        else:
            force.setParticleParameters(index, charge_value, sigma_value, epsilon_value)

    if charmm_lj and supplied14:
        for (first, second), (sigma, epsilon) in charmm_lj.pairs14.items():
            first_values, second_values = supplied14.get(first, {}), supplied14.get(second, {})
            sigma_name, eps_name = "sigma_14_angstrom", "epsilon_14_kcal_mol"
            if sigma_name in first_values and sigma_name in second_values and epsilon:
                intended = (first_values[sigma_name] + second_values[sigma_name]) / 2
                if not isclose(intended, sigma, rel_tol=1e-7, abs_tol=1e-9):
                    raise ValueError("declared CHARMM 1–4 radii require the matching native pair rule in the typed template")
            if eps_name in first_values and eps_name in second_values:
                intended = sqrt(first_values[eps_name] * second_values[eps_name])
                if not isclose(intended, epsilon, rel_tol=1e-7, abs_tol=1e-9):
                    raise ValueError("declared CHARMM 1–4 well depths require the matching native pair rule in the typed template")

    neighbors = [set() for _ in original]
    for first, second in topology.bonds():
        neighbors[first.index].add(second.index)
        neighbors[second.index].add(first.index)
    changed = charges.keys() | lj_changes.keys()
    charge_scale = 1 / 1.2 if forcefield == "amber19sb" else 1.0
    for index in range(force.getNumExceptions()):
        first, second, qprod, sigma, epsilon = force.getExceptionParameters(index)
        if first not in changed and second not in changed:
            continue
        old_q1, old_s1, old_e1 = original[first]
        old_q2, old_s2, old_e2 = original[second]
        new_q1, new_s1, new_e1 = updated[first]
        new_q2, new_s2, new_e2 = updated[second]
        qprod_value = qprod.value_in_unit(CHARGE**2)
        epsilon_value = epsilon.value_in_unit(KJ)
        is_near_neighbor = second in neighbors[first] or bool(neighbors[first] & neighbors[second])
        old_product = old_q1 * old_q2
        if old_product:
            scale = qprod_value / old_product
        elif is_near_neighbor:
            scale = 0.0
        else:
            scale = charge_scale
        if not charmm_lj and (first in lj_changes or second in lj_changes) and not is_near_neighbor:
            old_mixed = sqrt(old_e1 * old_e2)
            new_mixed = sqrt(new_e1 * new_e2)
            if old_mixed and epsilon_value:
                epsilon_value *= new_mixed / old_mixed
                ratio = sigma.value_in_unit(NM) / ((old_s1 + old_s2) / 2)
                sigma = ratio * (new_s1 + new_s2) / 2
            elif not old_mixed and new_mixed:
                epsilon_value = (0.5 if forcefield == "amber19sb" else 1.0) * new_mixed
                sigma = (new_s1 + new_s2) / 2
        force.setExceptionParameters(index, first, second, new_q1 * new_q2 * scale, sigma, epsilon_value)


def _mapped_terms(entries: list, mapping: dict[int, int], count: int) -> dict:
    terms = {}
    for entry in entries:
        indices = tuple(entry["atoms"])
        if len(indices) != count or any(type(index) is not int for index in indices) or len(set(indices)) != count:
            raise ValueError(f"expected {count} distinct indices for a fitted term")
        if all(index in mapping for index in indices):
            key = canonical(tuple(mapping[index] for index in indices))
            if key in terms:
                raise ValueError(f"duplicate fit for topology atoms {key}")
            terms[key] = entry
    return terms


def _bond_parameters(term):
    length = float(term["length_angstrom"])
    strength = float(term["k_kcal_mol_angstrom2"])
    if not np.isfinite((length, strength)).all() or length <= 0 or strength < 0:
        raise ValueError("invalid fitted bond equilibrium or force constant")
    return length / 10, strength * KCAL_TO_KJ * 100


def _angle_parameters(term):
    angle = float(term["angle_degrees"])
    strength = float(term["k_kcal_mol_rad2"])
    if not np.isfinite((angle, strength)).all() or not 0 < angle <= 180 or strength < 0:
        raise ValueError("invalid fitted angle equilibrium or force constant")
    return np.deg2rad(angle), strength * KCAL_TO_KJ


def patch_system(
    system: mm.System, topology, parameters: dict, mapping: dict[int, int], forcefield: str,
    *, metal_bonds=frozenset(), metal_angles=frozenset(),
) -> set[int]:
    """Apply terms to the typed parent and retain its boundary and exclusion conventions."""
    bonds = _mapped_terms(parameters.get("bonds", []), mapping, 2)
    angles = _mapped_terms(parameters.get("angles", []), mapping, 3)
    torsions = _mapped_terms(parameters.get("torsions", []), mapping, 4)
    charges = {mapping[row["atom"]]: float(row["charge_e"]) for row in parameters.get("charges", []) if row["atom"] in mapping}
    lj = {mapping[row["atom"]]: row for row in parameters.get("nonbonded", []) if row["atom"] in mapping}
    touched = set(charges) | set(lj)
    for key in list(bonds) + list(angles) + list(torsions):
        touched.update(key)
    actual_bonds = {pair(first.index, second.index) for first, second in topology.bonds()}
    if metal_bonds - actual_bonds:
        raise ValueError("the typed topology lost graph edges from the bonded metal model")
    seen_metal_bonds, seen_metal_angles = set(), set()
    bond_force, angle_force = None, None
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            if bond_force is None:
                bond_force = force
            for index in range(force.getNumBonds()):
                first, second, _, _ = force.getBondParameters(index)
                key = pair(first, second)
                if key in metal_bonds:
                    if key in seen_metal_bonds:
                        raise ValueError(f"the native force field supplies duplicate bonded metal springs for {key}")
                    seen_metal_bonds.add(key)
                term = bonds.pop(key, None) if key in actual_bonds else None
                if term:
                    force.setBondParameters(index, first, second, *_bond_parameters(term))
        elif isinstance(force, mm.HarmonicAngleForce):
            if angle_force is None:
                angle_force = force
            for index in range(force.getNumAngles()):
                first, second, third, _, _ = force.getAngleParameters(index)
                key = canonical((first, second, third))
                if key in metal_angles:
                    if key in seen_metal_angles:
                        raise ValueError(f"the native force field supplies duplicate bonded metal angles for {key}")
                    seen_metal_angles.add(key)
                term = angles.pop(key, None)
                if term:
                    force.setAngleParameters(index, first, second, third, *_angle_parameters(term))

    new_bonds = sorted(metal_bonds & bonds.keys())
    if new_bonds:
        if bond_force is None:
            bond_force = mm.HarmonicBondForce()
            system.addForce(bond_force)
        for key in new_bonds:
            bond_force.addBond(*key, *_bond_parameters(bonds.pop(key)))
    new_angles = sorted(metal_angles & angles.keys())
    if new_angles:
        if angle_force is None:
            angle_force = mm.HarmonicAngleForce()
            system.addForce(angle_force)
        for key in new_angles:
            angle_force.addAngle(*key, *_angle_parameters(angles.pop(key)))

    if bonds or angles:
        raise ValueError(f"fitted terms need a typed parent bond or angle: {list(bonds)[:5]} {list(angles)[:5]}")
    if torsions:
        _replace_proper_torsions(system, torsions, actual_bonds)

    _patch_cmaps(system, parameters.get("cmaps", []), mapping, actual_bonds, touched)
    _override_atom_parameters(system, topology, charges, lj, forcefield)
    return touched


def _replace_proper_torsions(system, torsions, bonds):
    periodic = mm.PeriodicTorsionForce()
    for key, fit in torsions.items():
        if not all(pair(a, b) in bonds for a, b in zip(key, key[1:])):
            raise ValueError(f"fitted proper torsion is not a covalent path: {key}")
        seen = set()
        for term in fit["terms"]:
            n = term["periodicity"]
            phase = float(term["phase_degrees"])
            strength = float(term["amplitude_kcal_mol"])
            if type(n) is not int or n < 1 or n in seen or not np.isfinite((phase, strength)).all():
                raise ValueError(f"invalid or repeated torsion Fourier term for atoms {key}")
            seen.add(n)
            periodic.addTorsion(*key, n, np.deg2rad(phase), strength * KCAL_TO_KJ)
        if not seen:
            raise ValueError(f"empty torsion fit for atoms {key}")
    for index in reversed(range(system.getNumForces())):
        original = system.getForce(index)
        if not isinstance(original, mm.PeriodicTorsionForce):
            continue
        kept = mm.PeriodicTorsionForce()
        kept.setName(original.getName())
        kept.setForceGroup(original.getForceGroup())
        kept.setUsesPeriodicBoundaryConditions(original.usesPeriodicBoundaryConditions())
        for term in range(original.getNumTorsions()):
            atoms_and_parameters = original.getTorsionParameters(term)
            if canonical(tuple(atoms_and_parameters[:4])) not in torsions:
                kept.addTorsion(*atoms_and_parameters)
        if kept.getNumTorsions() != original.getNumTorsions():
            system.removeForce(index)
            if kept.getNumTorsions():
                system.addForce(kept)
    system.addForce(periodic)


def _patch_cmaps(system, entries, mapping, bonds, touched):
    from .fitting.profiles import native_cmap_table

    if not entries:
        return
    replacement: dict[tuple[int, ...], np.ndarray] = {}
    for entry in entries:
        local = entry["torsions"]
        if len(local) != 2 or any(len(torsion) != 4 for torsion in local):
            raise ValueError("a fitted CMAP needs two four-atom torsions")
        if any(index not in mapping for torsion in local for index in torsion):
            continue
        first, second = (tuple(mapping[i] for i in torsion) for torsion in local)
        if first[1:] != second[:-1] or not all(pair(a, b) in bonds for a, b in zip(first, first[1:])) or pair(second[2], second[3]) not in bonds:
            raise ValueError("AMBER and GROMACS CMAP export requires an ordered five-atom covalent path")
        grid = np.asarray(entry["grid_kcal_mol"], dtype=float)
        size = len(grid)
        if grid.shape != (size, size) or size < 4 or not np.isfinite(grid).all():
            raise ValueError("the fitted CMAP grid must be a finite square periodic array")
        if not np.allclose(entry["angles_degrees"], np.arange(size) * (360.0 / size), atol=1e-6, rtol=0):
            raise ValueError("the fitted CMAP grid must use uniform 0-to-360 degree coordinates")
        key = (*first, *second)
        if key in replacement or (*second[::-1], *first[::-1]) in replacement:
            raise ValueError("duplicate fitted CMAP for a covalent path")
        table, tabulation = native_cmap_table(grid)
        if tabulation["status"] != "accepted":
            raise ValueError(
                f"CMAP {size}×{size} cannot be represented by the common Amber/GROMACS 24×24 table "
                f"within {tabulation['tolerance_kcal_mol']:.6g} kcal/mol. "
                f"Sampled interpolation error is {tabulation['max_sampled_error_kcal_mol']:.6g} kcal/mol."
            )
        replacement[key] = table
        touched.update(key)
    if not replacement:
        return

    for i in reversed(range(system.getNumForces())):
        existing = system.getForce(i)
        if not isinstance(existing, mm.CMAPTorsionForce):
            continue
        keep = mm.CMAPTorsionForce()
        keep.setUsesPeriodicBoundaryConditions(existing.usesPeriodicBoundaryConditions())
        keep.setForceGroup(existing.getForceGroup())
        for index in range(existing.getNumMaps()):
            keep.addMap(*existing.getMapParameters(index))
        for index in range(existing.getNumTorsions()):
            map_index, *indices = existing.getTorsionParameters(index)
            reverse = (*indices[4:][::-1], *indices[:4][::-1])
            if tuple(indices) not in replacement and reverse not in replacement:
                keep.addTorsion(map_index, *indices)
        system.removeForce(i)
        if keep.getNumTorsions():
            system.addForce(keep)
    new = mm.CMAPTorsionForce()
    for indices, grid in replacement.items():
        index = new.addMap(len(grid), (grid.T.ravel() * KCAL_TO_KJ).tolist())
        new.addTorsion(index, *indices)
    system.addForce(new)


def _alias(number: int) -> str:
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if not 0 <= number < len(alphabet)**3:
        raise ValueError("AMBER export supports at most 46656 internally assigned atom types")
    return "U" + alphabet[number // 1296] + alphabet[(number // 36) % 36] + alphabet[number % 36]


def parmed_structure(topology, system: mm.System, positions, reference_types: list[str], fitted: set[int]):
    """Convert native force tables while retaining exact CHARMM pair-specific LJ."""
    lj = read_charmm_lj(system)
    convertible = system
    if lj:
        convertible = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
        nonbonded = nonbonded_force(convertible)
        for index in range(nonbonded.getNumParticles()):
            charge, _, _ = nonbonded.getParticleParameters(index)
            nonbonded.setParticleParameters(index, charge, *lj.particle(index))
        for index in range(nonbonded.getNumExceptions()):
            first, second, charge_prod, sigma, epsilon = nonbonded.getExceptionParameters(index)
            if pair(first, second) in lj.pairs14:
                sigma, epsilon = lj.pairs14[pair(first, second)]
            nonbonded.setExceptionParameters(index, first, second, charge_prod, sigma, epsilon)
        for index in sorted(lj.force_indices, reverse=True):
            convertible.removeForce(index)
        _adapt_charmm_bonded_forces(topology, convertible)

    structure = parmed.openmm.load_topology(topology, convertible, xyz=positions, condense_atom_types=False)
    if structure.unknown_functional:
        raise ValueError("the source contains unsupported force functions; exact ParmEd conversion is unavailable")
    _connect_water_sites(structure, system)

    classes = {}
    types_by_lj_index: dict[int, dict[str, object]] = {}
    for atom in structure.atoms:
        charmm_type = lj.types[atom.idx] if lj else None
        signature = (
            reference_types[atom.idx], atom.atomic_number, round(atom.mass, 6), round(atom.sigma, 10),
            round(atom.epsilon, 10), charmm_type, atom.idx if atom.idx in fitted else None,
        )
        atom_type = classes.get(signature)
        if atom_type is None:
            atom_type = atom.atom_type
            atom_type.name = atom_type.bond_type = _alias(len(classes))
            atom_type.number = len(classes) + 1
            classes[signature] = atom_type
        atom.atom_type = atom_type
        atom.type = atom_type.name
        if lj:
            types_by_lj_index.setdefault(charmm_type, {})[atom_type.name] = atom_type

    if lj:
        indices = sorted(types_by_lj_index)
        for offset, first in enumerate(indices):
            sigma1, epsilon1 = lj.pair_parameters(first, first)
            for second in indices[offset + 1:]:
                sigma2, epsilon2 = lj.pair_parameters(second, second)
                sigma, epsilon = lj.pair_parameters(first, second)
                expected_eps = sqrt(epsilon1 * epsilon2)
                expected_sigma = (sigma1 + sigma2) / 2
                if isclose(epsilon, expected_eps, rel_tol=1e-8, abs_tol=1e-12) and (
                    epsilon == 0 or isclose(sigma, expected_sigma, rel_tol=1e-8, abs_tol=1e-12)
                ):
                    continue
                for first_type in types_by_lj_index[first].values():
                    for second_type in types_by_lj_index[second].values():
                        distance = sigma * 10 * SIGMA_TO_RMIN
                        energy = epsilon / KCAL_TO_KJ
                        first_type.add_nbfix(second_type.name, distance, energy)
                        second_type.add_nbfix(first_type.name, distance, energy)
        _store_charmm_lj14(structure, lj)
        _set_gromacs_angle_functions(structure)
    return structure


def _adapt_charmm_bonded_forces(topology, system):
    """Split Urey–Bradley terms and normalize the wrapped harmonic improper expression."""
    covalent = {pair(first.index, second.index) for first, second in topology.bonds()}
    neighbors = [set() for _ in range(topology.getNumAtoms())]
    for first, second in covalent:
        neighbors[first].add(second)
        neighbors[second].add(first)
    bonds, urey_bradley = mm.HarmonicBondForce(), mm.HarmonicBondForce()
    indices = []
    for index, force in enumerate(system.getForces()):
        if isinstance(force, mm.HarmonicBondForce):
            indices.append(index)
            for term in range(force.getNumBonds()):
                first, second, length, strength = force.getBondParameters(term)
                if pair(first, second) in covalent:
                    bonds.addBond(first, second, length, strength)
                elif neighbors[first] & neighbors[second]:
                    urey_bradley.addBond(first, second, length, strength)
                else:
                    raise ValueError("a CHARMM quadratic distance term is neither a covalent bond nor Urey–Bradley 1–3")
        if isinstance(force, mm.CustomTorsionForce):
            expression = "".join(force.getEnergyFunction().split())
            native = "k*min(dtheta,2*pi-dtheta)^2;dtheta=abs(theta-theta0);pi=3.141592653589793"
            parameters = [force.getPerTorsionParameterName(term) for term in range(force.getNumPerTorsionParameters())]
            if expression == native and parameters == ["k", "theta0"]:
                force.setEnergyFunction(
                    "k*dtheta_torus^2;dtheta_torus=min(dtheta,2*pi-dtheta);dtheta=abs(theta-theta0);pi=3.141592653589793"
                )
    if urey_bradley.getNumBonds():
        for index in reversed(indices):
            system.removeForce(index)
        system.addForce(bonds)
        system.addForce(urey_bradley)


def _store_charmm_lj14(structure, lj):
    """Preserve a typed 1–4 pair override in the CHAMBER table and the explicit pair list."""
    observed = {}
    for (first, second), (sigma, epsilon) in lj.pairs14.items():
        first_type = structure.atoms[first].atom_type
        second_type = structure.atoms[second].atom_type
        key = tuple(sorted((first_type.name, second_type.name)))
        current = (sigma, epsilon)
        if key in observed and not np.allclose(current, observed[key], rtol=1e-8, atol=1e-10):
            raise ValueError("different CHARMM 1–4 interactions share one type pair and cannot be stored in CHAMBER")
        if key in observed:
            continue
        observed[key] = current
        sigma12, eps12 = lj.pair_parameters(lj.types[first], lj.types[second])
        if isclose(eps12, epsilon, rel_tol=1e-8, abs_tol=1e-10) and (
            epsilon == 0 or isclose(sigma12, sigma, rel_tol=1e-8, abs_tol=1e-10)
        ):
            continue
        rmin12, rmin14 = sigma12 * 10 * SIGMA_TO_RMIN, sigma * 10 * SIGMA_TO_RMIN
        eps12, eps14 = eps12 / KCAL_TO_KJ, epsilon / KCAL_TO_KJ
        first_type.add_nbfix(second_type.name, rmin12, eps12, rmin14, eps14)
        second_type.add_nbfix(first_type.name, rmin12, eps12, rmin14, eps14)


def _set_gromacs_angle_functions(structure):
    endpoints = {pair(term.atom1.idx, term.atom2.idx) for term in structure.urey_bradleys}
    represented = set()
    for angle in structure.angles:
        key = pair(angle.atom1.idx, angle.atom3.idx)
        if key in endpoints:
            if key in represented:
                raise ValueError("ambiguous Urey–Bradley endpoints cannot be written as GROMACS type-5 angles")
            angle.funct = 5
            represented.add(key)
    if len(endpoints) != len(structure.urey_bradleys) or represented != endpoints:
        raise ValueError("a Urey–Bradley term has no unique matching GROMACS angle")


def _connect_water_sites(structure, system):
    """Give ParmEd a geometric parent bond for a massless three-point water frame."""
    coordinates = structure.coordinates
    for index in range(system.getNumParticles()):
        if not system.isVirtualSite(index):
            continue
        site = system.getVirtualSite(index)
        if not isinstance(site, mm.ThreeParticleAverageSite):
            raise ValueError("this virtual-site form cannot be encoded losslessly by both engine exporters")
        extra = structure.atoms[index]
        parent = structure.atoms[site.getParticle(0)]
        children = [structure.atoms[site.getParticle(i)] for i in (1, 2)]
        weights = [site.getWeight(i) for i in range(3)]
        if parent.atomic_number != 8 or any(child.atomic_number != 1 for child in children) or not isclose(weights[1], weights[2]):
            raise ValueError("only a symmetric bisector water virtual site has a portable ParmEd frame")
        extra.weights = weights
        if extra.bonds:
            # An imported Amber topology can already carry the native O–M bond.
            existing = extra.bonds[0]
            if len(extra.bonds) != 1 or (parent is not existing.atom1 and parent is not existing.atom2):
                raise ValueError("a water virtual site must have just its expected oxygen parent bond")
            continue
        distance = float(np.linalg.norm(coordinates[parent.idx] - coordinates[extra.idx]))
        frame_bond = parmed.topologyobjects.BondType(0.0, distance, list=structure.bond_types)
        structure.bond_types.append(frame_bond)
        structure.bonds.append(parmed.topologyobjects.Bond(parent, extra, type=frame_bond))

