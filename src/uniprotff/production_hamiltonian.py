"""Native nonbonded settings for periodic CHARMM36m production."""

from __future__ import annotations

import numpy as np
import openmm as mm
from openmm import unit

from ._topology_openmm import nonbonded_force, read_charmm_lj

CHARMM_LJ_SWITCH_NM = 1.0
CHARMM_CUTOFF_NM = 1.2


def check_periodic_cutoff(vectors_nm, cutoff_nm: float) -> None:
    vectors = np.asarray(vectors_nm, dtype=float)
    volume = abs(float(np.linalg.det(vectors)))
    areas = np.linalg.norm(np.cross(vectors, np.roll(vectors, 1, axis=0)), axis=1)
    if not np.isfinite(volume) or not np.isfinite(areas).all() or min(areas) <= 0 or volume <= 0:
        raise ValueError("invalid periodic box for production")
    height = volume / max(areas)
    if height <= 2 * cutoff_nm + 1e-12:
        raise ValueError(
            f"minimum periodic box height {height:.4g} nm is too small for {cutoff_nm} nm cutoff. "
            "Use the default solvated build or increase build --padding."
        )


def _power_switched(power: int) -> str:
    """Integrate the GROMACS force-switch polynomial for one inverse power."""
    start, cutoff = CHARMM_LJ_SWITCH_NM, CHARMM_CUTOFF_NM
    width = cutoff - start
    scale = cutoff ** (power + 2)
    # The force and its slope vanish at cutoff. Integrate the quadratic and
    # cubic force terms, then choose the energy constant so V(cutoff) is zero.
    cubic = -power * ((power + 1) * start - (power + 4) * cutoff) / (3 * scale * width**2)
    quartic = power * ((power + 1) * start - (power + 3) * cutoff) / (4 * scale * width**3)
    shift = -cutoff**(-power) - cubic * width**3 - quartic * width**4
    return f"1/r^{power}+({cubic:.17g})*x^3+({quartic:.17g})*x^4+({shift:.17g})"


def _force_switched(potential: str) -> str:
    return (
        f"{potential};v12={_power_switched(12)};v6={_power_switched(6)};"
        f"x=max(r-{CHARMM_LJ_SWITCH_NM:g},0)"
    )


def _regular_lj_force(system: mm.System, electrostatics: mm.NonbondedForce) -> mm.CustomNonbondedForce:
    """Split regular LJ from Coulomb, leaving every native exception in place."""
    energy, definitions = _force_switched("4*sqrt(epsilon1*epsilon2)*(s^12*v12-s^6*v6)").split(";", 1)
    dispersion = mm.CustomNonbondedForce(f"{energy};s=0.5*(sigma1+sigma2);{definitions}")
    dispersion.setName("LennardJones")
    dispersion.setForceGroup(electrostatics.getForceGroup())
    dispersion.addPerParticleParameter("sigma")
    dispersion.addPerParticleParameter("epsilon")
    for index in range(electrostatics.getNumParticles()):
        charge, sigma, epsilon = electrostatics.getParticleParameters(index)
        dispersion.addParticle([sigma.value_in_unit(unit.nanometer), epsilon.value_in_unit(unit.kilojoule_per_mole)])
        electrostatics.setParticleParameters(index, charge, sigma, 0 * unit.kilojoule_per_mole)
    for index in range(electrostatics.getNumExceptions()):
        first, second, *_ = electrostatics.getExceptionParameters(index)
        dispersion.addExclusion(first, second)
    system.addForce(dispersion)
    return dispersion


def describe_openmm_charmm(system: mm.System, *, force_switched: bool = False) -> dict:
    """Describe the actual CHARMM nonbonded settings in a production System."""
    electrostatics = nonbonded_force(system)
    dispersion = next(
        (force for force in system.getForces()
         if isinstance(force, mm.CustomNonbondedForce) and force.getName() == "LennardJones"),
        electrostatics,
    )
    built_in_switch = dispersion.getUseSwitchingFunction()
    periodic = {
        mm.NonbondedForce.NoCutoff: "NoCutoff",
        mm.NonbondedForce.CutoffNonPeriodic: "CutoffNonPeriodic",
        mm.NonbondedForce.CutoffPeriodic: "CutoffPeriodic",
        mm.NonbondedForce.Ewald: "Ewald",
        mm.NonbondedForce.PME: "PME",
        mm.NonbondedForce.LJPME: "LJPME",
    }
    return {
        "source": "CHARMM36m production protocol" if force_switched else "legacy OpenMM export XML",
        "forcefield": "charmm36m",
        "electrostatics": {
            "method": periodic[electrostatics.getNonbondedMethod()],
            "cutoff_nm": electrostatics.getCutoffDistance().value_in_unit(unit.nanometer),
            "ewald_error_tolerance": electrostatics.getEwaldErrorTolerance(),
        },
        "van_der_waals": {
            "method": periodic[dispersion.getNonbondedMethod()],
            "modifier": "Force-switch" if force_switched else "Potential-switch" if built_in_switch else "None",
            "cutoff_nm": dispersion.getCutoffDistance().value_in_unit(unit.nanometer),
            "switch_nm": (CHARMM_LJ_SWITCH_NM if force_switched else
                          dispersion.getSwitchingDistance().value_in_unit(unit.nanometer) if built_in_switch else None),
            "dispersion_correction": (
                dispersion.getUseLongRangeCorrection() if isinstance(dispersion, mm.CustomNonbondedForce)
                else dispersion.getUseDispersionCorrection()
            ),
        },
        **({"protocol": "gromacs-force-switch-12-6-v1", "lj_expression": dispersion.getEnergyFunction()}
           if force_switched else {}),
    }


def configure_openmm_charmm(system: mm.System, frame_box) -> dict:
    """Apply the same CHARMM force-switch protocol as GROMACS production."""
    for vectors in (system.getDefaultPeriodicBoxVectors(), frame_box):
        check_periodic_cutoff(unit.Quantity(vectors).value_in_unit(unit.nanometer), CHARMM_CUTOFF_NM)
    electrostatics = nonbonded_force(system)
    if (
        electrostatics.getNonbondedMethod() != mm.NonbondedForce.PME
        or electrostatics.getNumParticleParameterOffsets()
        or electrostatics.getNumExceptionParameterOffsets()
    ):
        raise ValueError("CHARMM36m production requires a fixed additive PME electrostatic force")
    tabulated = [force for force in system.getForces() if isinstance(force, mm.CustomNonbondedForce)]
    if tabulated:
        if len(tabulated) != 1 or read_charmm_lj(system) is None or any(
            electrostatics.getParticleParameters(i)[2].value_in_unit(unit.kilojoule_per_mole)
            for i in range(electrostatics.getNumParticles())
        ):
            raise ValueError("CHARMM36m production requires one unambiguous native Lennard-Jones force")
        dispersion = tabulated[0]
        dispersion.setEnergyFunction(_force_switched("acoef(type1,type2)*v12-bcoef(type1,type2)*v6"))
    else:
        dispersion = _regular_lj_force(system, electrostatics)
    electrostatics.setCutoffDistance(CHARMM_CUTOFF_NM * unit.nanometer)
    electrostatics.setUseSwitchingFunction(False)
    electrostatics.setUseDispersionCorrection(False)
    dispersion.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    dispersion.setCutoffDistance(CHARMM_CUTOFF_NM * unit.nanometer)
    dispersion.setUseSwitchingFunction(False)
    dispersion.setUseLongRangeCorrection(False)
    return describe_openmm_charmm(system, force_switched=True)
