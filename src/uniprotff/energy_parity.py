"""Native single-point energy comparison for multi-engine topology exports."""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import openmm as mm
import parmed
from openmm import unit
from parmed.amber import AmberAsciiRestart
from parmed.constants import AMBER_ELECTROSTATIC
from parmed.gromacs import GromacsGroFile

from .external_tools import configured_tool, tool_path, validate_tool
from ._topology_openmm import pair, read_charmm_lj
from .storage import digest_file, read_json, write_json


GROUPS = ("bond", "angle_and_urey_bradley", "torsion_and_improper", "cmap",
          "lj_14", "coulomb_14", "lj", "coulomb")
# Finite precision in the native reports and the charge conversion used by Amber.
ABS_TOL_KJ = 0.02
REL_TOL = 0.000075
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][-+]?\d+)?"

GMX_TERMS = {
    "bond": ("Bond", "G96Bond", "Morse"),
    "angle_and_urey_bradley": ("Angle", "G96Angle", "U-B"),
    "torsion_and_improper": ("Proper Dih.", "Ryckaert-Bell.", "Improper Dih.", "Per. Imp. Dih."),
    "cmap": ("CMAP Dih.",),
    "lj_14": ("LJ-14",),
    "coulomb_14": ("Coulomb-14",),
    "lj": ("LJ (SR)",),
    "coulomb": ("Coulomb (SR)",),
    "total": ("Potential",),
}
AMBER_TERMS = {
    "bond": ("BOND",),
    "angle_and_urey_bradley": ("ANGLE", "UB"),
    "torsion_and_improper": ("DIHED", "IMP"),
    "cmap": ("CMAP",),
    "lj_14": ("1-4 VDW",),
    "coulomb_14": ("1-4 EEL",),
    "lj": ("VDWAALS",),
    "coulomb": ("EEL",),
}


def _run(executable: Path, arguments: list[str], directory: Path, log: str, *, input_text=None) -> str:
    result = subprocess.run(
        [str(executable), *map(str, arguments)], cwd=directory, capture_output=True, text=True, input=input_text,
        env={**os.environ, "LC_ALL": "C", "OMP_NUM_THREADS": "1", "GMX_MAXBACKUP": "-1"},
    )
    combined = result.stdout + result.stderr
    (directory / log).write_text(combined)
    if result.returncode:
        raise RuntimeError(f"{executable.name} exited with {result.returncode}; inspect {directory / log}")
    return combined


def _group(raw: dict[str, float], definitions: dict, factor: float = 1.0) -> dict[str, float]:
    return {group: math.fsum(raw[name] for name in names if name in raw) * factor
            for group, names in definitions.items()}


def _gromacs_energies(dump: str) -> tuple[dict, list[str]]:
    separator = "    Av. Energy    Sum Energy"
    parts = dump.split(separator)
    if len(parts) != 2:
        raise ValueError("GROMACS energy file must contain exactly one energy frame")
    components = set(re.findall(r"^\s*\d+\s+(\S.*?)\s+\([^)]*\)\s*$", parts[0], re.MULTILINE))
    row = re.compile(rf"^\s*(\S.*?)\s+({NUMBER})(?:\s|$)")
    raw = {}
    for line in parts[1].splitlines():
        if (match := row.match(line)) and match[1] in components:
            raw[match[1]] = float(match[2])
        elif raw:
            break
    if "Potential" not in raw or raw.keys() != components:
        raise ValueError(f"GROMACS energy frame lacks components: {sorted(components - raw.keys())}")
    supported = {term for terms in GMX_TERMS.values() for term in terms}
    return {"raw_kj_mol": raw, "grouped_kj_mol": _group(raw, GMX_TERMS)}, sorted(raw.keys() - supported)


def _amber_energies(output: str) -> tuple[dict, list[str]]:
    if "FINAL RESULTS" not in output:
        raise ValueError("Amber did not write final single-point energies")
    finals = output.rsplit("FINAL RESULTS", 1)[1].split("TIMINGS", 1)[0]
    header = re.search(rf"^\s*NSTEP[^\n]*\n\s*\d+\s+({NUMBER})", finals, re.MULTILINE)
    key_value = rf"([A-Z][A-Z0-9 -]*?|1-4 [A-Z]+)\s*=\s*({NUMBER})"
    raw = {key.strip(): float(value.upper().replace("D", "E")) for key, value in re.findall(key_value, finals)}
    required = {"BOND", "ANGLE", "DIHED", "VDWAALS", "EEL", "1-4 VDW", "1-4 EEL"}
    if not header or not required <= raw.keys():
        raise ValueError(f"incomplete Amber energy table, missing {sorted(required - raw.keys())}")
    supported = {term for terms in AMBER_TERMS.values() for term in terms}
    unsupported = sorted(key for key in raw.keys() - supported if raw[key])
    groups = _group(raw, AMBER_TERMS, 4.184)
    # The independently printed total has only five significant figures.
    groups["total"] = math.fsum(groups.values())
    total = float(header[1].upper().replace("D", "E")) * 4.184
    return {"raw_kcal_mol": raw, "grouped_kj_mol": groups,
            "native_total_kj_mol": total}, unsupported


def _gromacs(gmx: Path, exports: Path, work: Path, cutoff: float) -> tuple[dict, list[str]]:
    version = _run(gmx, ["--version"], work, "gmx-version.log")
    if not re.search(r"GROMACS version:\s+2026\.4(?:\s|$)", version):
        raise ValueError(f"expected GROMACS 2026.4 at {gmx}; inspect {work / 'gmx-version.log'}")
    mdp = {
        "integrator": "md", "nsteps": 0, "continuation": "yes", "pbc": "xyz",
        "cutoff-scheme": "Verlet", "nstlist": 10, "verlet-buffer-tolerance": -1,
        "rlist": cutoff, "rcoulomb": cutoff, "rvdw": cutoff,
        "coulombtype": "Cut-off", "coulomb-modifier": "None",
        "vdwtype": "Cut-off", "vdw-modifier": "None", "DispCorr": "no",
        "constraints": "none", "comm-mode": "none", "nstenergy": 1, "nstcalcenergy": 1,
    }
    (work / "parity.mdp").write_text("".join(f"{option} = {value}\n" for option, value in mdp.items()))
    _run(gmx, ["grompp", "-f", work / "parity.mdp", "-c", work / "frame.gro",
               "-p", exports / "system.top", "-o", work / "parity.tpr",
               "-po", work / "effective.mdp"], work, "grompp.log")
    _run(gmx, ["mdrun", "-deffnm", "parity", "-rerun", "frame.gro", "-ntmpi", "1",
               "-ntomp", "1", "-nb", "cpu"], work, "mdrun.log")
    dump = _run(gmx, ["dump", "-e", "parity.edr"], work, "energy.log")
    values, unsupported = _gromacs_energies(dump)
    return {"executable": str(gmx), "version": "2026.4", **values}, unsupported


def _amber(pmemd: Path, exports: Path, work: Path, cutoff: float) -> tuple[dict, list[str]]:
    (work / "single-point.in").write_text(
        "UniProtFF single point\n &cntrl\n"
        f" imin=1, maxcyc=0, ntmin=1, ncyc=0, ntpr=1, ntb=0, igb=0, cut={10 * cutoff:.8f}, ntc=1, ntf=1,\n"
        " /\n"
    )
    log = "sander.log" if pmemd.name.lower().startswith("sander") else "pmemd.log"
    _run(pmemd, ["-O", "-i", "single-point.in", "-o", "single-point.out",
                 "-p", exports / "system.prmtop", "-c", "frame.rst7",
                 "-r", "single-point.rst7", "-inf", "single-point.info"], work, log)
    amber = (work / "single-point.out").read_text()
    version = re.search(r"Amber\s+26\s+(PMEMD|SANDER)", amber, re.IGNORECASE)
    if not version:
        raise ValueError(f"expected Amber 26 PMEMD or Sander at {pmemd}; inspect {work / 'single-point.out'}")
    values, unsupported = _amber_energies(amber)
    return {"executable": str(pmemd), "version": "26", "backend": version[1].upper(), **values}, unsupported


def _force_group(force: mm.Force) -> str | None:
    if isinstance(force, mm.HarmonicAngleForce):
        return "angle_and_urey_bradley"
    if isinstance(force, (mm.PeriodicTorsionForce, mm.RBTorsionForce)):
        return "torsion_and_improper"
    if isinstance(force, mm.CustomTorsionForce):
        expression = "".join(force.getEnergyFunction().split())
        wrapping = ("k*min(dtheta,2*pi-dtheta)^2;",
                    "k*dtheta_torus^2;dtheta_torus=min(dtheta,2*pi-dtheta);")
        definitions = {f"{prefix}dtheta=abs(theta-theta0);pi={math.pi}" for prefix in wrapping}
        definitions.add(
            "k*dtheta_torus^2;dtheta_torus=dtheta-floor(dtheta/(2*pi)+0.5)*(2*pi);"
            "dtheta=theta-theta0;pi=3.141593;"
        )
        parameters = [force.getPerTorsionParameterName(i) for i in range(force.getNumPerTorsionParameters())]
        if expression in definitions and parameters == ["k", "theta0"]:
            return "torsion_and_improper"
    if isinstance(force, mm.CMAPTorsionForce):
        return "cmap"
    if isinstance(force, mm.CustomNonbondedForce) and force.getName() == "LennardJones":
        return "lj"
    if isinstance(force, mm.CustomBondForce) and force.getName() == "LennardJones14":
        return "lj_14"
    return None


def _split_nonbonded(system: mm.System, original: mm.NonbondedForce, *, periodic: bool = False) -> None:
    """Add four native OpenMM forces retaining the original excluded-pair list."""
    for group, particle_q, particle_lj, exception_q, exception_lj in (
        ("coulomb", True, False, False, False),
        ("lj", False, True, False, False),
        ("coulomb_14", False, False, True, False),
        ("lj_14", False, False, False, True),
    ):
        force = mm.NonbondedForce()
        if periodic:
            force.setNonbondedMethod(original.getNonbondedMethod())
            force.setCutoffDistance(original.getCutoffDistance())
            force.setPMEParameters(*original.getPMEParameters())
            force.setExceptionsUsePeriodicBoundaryConditions(original.getExceptionsUsePeriodicBoundaryConditions())
        else:
            force.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
        force.setUseDispersionCorrection(False)
        force.setForceGroup(GROUPS.index(group))
        for index in range(original.getNumParticles()):
            charge, sigma, epsilon = original.getParticleParameters(index)
            force.addParticle(charge if particle_q else 0.0, sigma, epsilon if particle_lj else 0.0)
        for index in range(original.getNumExceptions()):
            first, second, charge, sigma, epsilon = original.getExceptionParameters(index)
            force.addException(first, second, charge if exception_q else 0.0, sigma, epsilon if exception_lj else 0.0)
        system.addForce(force)


def _split_harmonic_bonds(system: mm.System, force: mm.HarmonicBondForce, urey: set, *, periodic: bool = False) -> None:
    bond, angle = mm.HarmonicBondForce(), mm.HarmonicBondForce()
    if periodic and force.usesPeriodicBoundaryConditions():
        bond.setUsesPeriodicBoundaryConditions(True)
        angle.setUsesPeriodicBoundaryConditions(True)
    for index in range(force.getNumBonds()):
        first, second, length, strength = force.getBondParameters(index)
        destination = angle if pair(first, second) in urey else bond
        destination.addBond(first, second, length, strength)
    for group, terms in (("bond", bond), ("angle_and_urey_bradley", angle)):
        if terms.getNumBonds():
            terms.setForceGroup(GROUPS.index(group))
            system.addForce(terms)


def _openmm(system: mm.System, coordinates: np.ndarray, topology: dict) -> tuple[dict, np.ndarray, list[str]]:
    read_charmm_lj(system)  # Validate the custom Lennard-Jones and 1–4 definitions.
    urey = {pair(*term["atoms"]) for term in topology.get("urey_bradleys", [])}
    if urey & {pair(*term["atoms"]) for term in topology.get("bonds", [])}:
        return {}, coordinates, ["overlapping covalent and Urey–Bradley distance terms"]
    unsupported = []
    for index in reversed(range(system.getNumForces())):
        force = system.getForce(index)
        # A force field can register an improper generator without assigning a torsion.
        if isinstance(force, mm.CMMotionRemover) or (
            isinstance(force, mm.CustomTorsionForce) and force.getNumTorsions() == 0
        ):
            system.removeForce(index)
            continue
        if isinstance(force, mm.HarmonicBondForce):
            _split_harmonic_bonds(system, force, urey)
            system.removeForce(index)
            continue
        if isinstance(force, mm.NonbondedForce):
            if force.getNumParticleParameterOffsets() or force.getNumExceptionParameterOffsets():
                unsupported.append("NonbondedForce parameter offsets")
                continue
            _split_nonbonded(system, force)
            system.removeForce(index)
            continue
        group = _force_group(force)
        if group is None:
            unsupported.append(f"{force.__class__.__name__} ({force.getName()})")
            continue
        force.setForceGroup(GROUPS.index(group))
        if isinstance(force, mm.CustomNonbondedForce):
            force.setNonbondedMethod(mm.CustomNonbondedForce.NoCutoff)
            force.setUseLongRangeCorrection(False)
        elif hasattr(force, "setUsesPeriodicBoundaryConditions"):
            force.setUsesPeriodicBoundaryConditions(False)
    if unsupported:
        return {}, coordinates, sorted(set(unsupported))

    integrator = mm.VerletIntegrator(0.001)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions(coordinates)
    if system.getNumConstraints():
        context.applyConstraints(1e-8)
    context.computeVirtualSites()
    state = context.getState(getPositions=True)
    evaluated = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    groups = {
        group: context.getState(getEnergy=True, groups={index}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        for index, group in enumerate(GROUPS)
    }
    groups["total"] = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    if not np.isfinite(evaluated).all():
        raise ValueError("OpenMM constraint or virtual-site projection generated a nonfinite coordinate")
    return {"version": mm.Platform.getOpenMMVersion(), "platform": "Reference",
            "grouped_kj_mol": groups}, evaluated, unsupported


def _load_inputs(exports: Path, report: dict) -> tuple[dict, mm.System, parmed.Structure, np.ndarray]:
    names = {"topology-ir.json", "system.gro", "system.top", "system.inpcrd", "system.prmtop", "system.xml"}
    names.update(path.name for path in exports.glob("*.itp"))
    missing = sorted(name for name in names if not (exports / name).is_file())
    if missing:
        raise ValueError(f"export Amber, GROMACS and OpenMM together; missing {', '.join(missing)} in {exports}")
    report["input_sha256"] = {name: digest_file(exports / name) for name in sorted(names)}
    declared_path = exports / "export-report.json"
    if declared_path.is_file():
        declared = read_json(declared_path).get("artifact_sha256", {})
        bad = sorted(name for name, digest in report["input_sha256"].items()
                     if name in declared and declared[name] != digest)
        if bad:
            raise ValueError(f"input files changed since export: {', '.join(bad)}")
        report["input_sha256"]["export-report.json"] = digest_file(declared_path)
    topology = read_json(exports / "topology-ir.json")
    atoms = topology.get("atoms", [])
    if topology.get("atom_index_base") != 0 or not atoms or any(atom.get("index") != i for i, atom in enumerate(atoms)):
        raise ValueError("the topology needs a contiguous, zero-based atom map")
    coordinates = np.asarray([atom.get("position_angstrom") for atom in atoms], dtype=float) / 10
    if coordinates.shape != (len(atoms), 3) or not np.isfinite(coordinates).all():
        raise ValueError("the topology atom map lacks finite Cartesian coordinates")
    system = mm.XmlSerializer.deserialize((exports / "system.xml").read_text())
    gro = GromacsGroFile.parse(str(exports / "system.gro"), skip_bonds=True)
    amber = parmed.load_file(str(exports / "system.prmtop"))
    amber_rst = AmberAsciiRestart(str(exports / "system.inpcrd"), "r")
    if len(atoms) != len(gro.atoms) or len(atoms) != len(amber.atoms) or len(atoms) != system.getNumParticles():
        raise ValueError("Amber, GROMACS, OpenMM and TopologyIR particle counts differ")
    if any(atom.name != expected["name"][:5] for atom, expected in zip(gro.atoms, atoms)):
        raise ValueError("GROMACS atom order does not match the topology atom map")
    if not np.allclose(gro.coordinates / 10, coordinates, rtol=0, atol=0.00051):
        raise ValueError("GROMACS export coordinates differ from the topology atom map")
    if amber_rst.coordinates.size != coordinates.size or not np.allclose(
        amber_rst.coordinates.reshape(coordinates.shape) / 10, coordinates, rtol=0, atol=1.0e-7,
    ):
        raise ValueError("Amber export coordinates differ from the topology atom map")
    if any(amber.parm_data.get("LENNARD_JONES_CCOEF", ())):
        raise ValueError("Amber 12–6–4 C4 terms require corresponding GROMACS and OpenMM potentials")
    return topology, system, gro, coordinates


def _write_frame(gro: parmed.Structure, coordinates: np.ndarray, work: Path, box: float) -> None:
    gro.coordinates = coordinates * 10
    gro.box = [box * 10] * 3 + [90, 90, 90]
    GromacsGroFile.write(gro, str(work / "frame.gro"), precision=8, combine="all")
    restart = AmberAsciiRestart(str(work / "frame.rst7"), "w", natom=len(coordinates), hasbox=False)
    try:
        restart.coordinates = coordinates * 10
    finally:
        restart.close()


def _standardize_amber_coulomb(amber: dict) -> None:
    """Compare Amber prmtop electrostatics using the OpenMM physical prefactor."""
    amber_kj_nm = AMBER_ELECTROSTATIC**2 * 4.184 / 10.0
    openmm_kj_nm = 138.935456
    factor = openmm_kj_nm / amber_kj_nm
    native = amber["grouped_kj_mol"]
    comparable = {group: native[group] for group in GROUPS}
    for group in ("coulomb_14", "coulomb"):
        comparable[group] *= factor
    comparable["total"] = math.fsum(comparable.values())
    amber["native_grouped_kj_mol"] = native
    amber["grouped_kj_mol"] = comparable
    amber["coulomb_prefactor_normalization"] = {
        "native_kj_mol_nm_per_e2": amber_kj_nm,
        "reference_kj_mol_nm_per_e2": openmm_kj_nm,
        "factor": factor,
    }


def _comparison(engines: dict) -> dict:
    compared = {}
    for group in (*GROUPS, "total"):
        values = {engine: report["grouped_kj_mol"][group] for engine, report in engines.items()}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"nonfinite single-point energy in {group}")
        spread = max(values.values()) - min(values.values())
        limit = ABS_TOL_KJ + REL_TOL * max(abs(value) for value in values.values())
        compared[group] = {"values_kj_mol": values, "spread_kj_mol": spread,
                           "tolerance_kj_mol": limit, "passed": spread <= limit}
    return compared


def _amber_linear_angle_diagnostic(topology: Path, frame: Path, result: dict) -> dict | None:
    """Recognize near-linear Amber angle saturation while retaining strict energies."""
    from openmm import app

    limit = result["tolerance_kj_mol"]
    values = result["values_kj_mol"]
    if abs(values["gromacs"] - values["openmm"]) > limit:
        return None
    native = app.AmberPrmtopFile(str(topology))
    coordinates = np.asarray(app.AmberInpcrdFile(str(frame)).positions.value_in_unit(unit.angstrom))
    angles = np.asarray(native._prmtop.getAngles(), dtype=float)
    if not angles.size:
        return None
    a, b, c = angles[:, :3].astype(int).T
    left, right = coordinates[a] - coordinates[b], coordinates[c] - coordinates[b]
    lengths = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    if not np.all(lengths > 0):
        return None
    cosine = np.sum(left * right, axis=1) / lengths
    saturated = np.abs(cosine) > 0.999
    if not saturated.any():
        return None
    ordinary = np.arccos(np.clip(cosine, -1, 1))
    clipped = np.arccos(np.clip(cosine, -0.999, 0.999))
    k, equilibrium = angles[:, 3], angles[:, 4]
    expected = float(np.sum(k * ((clipped - equilibrium)**2 - (ordinary - equilibrium)**2)))
    observed = values["amber"] - values["openmm"]
    if abs(expected) <= limit or abs(observed - expected) > limit:
        return None
    atoms = list(native.topology.atoms())
    affected = [{
        "atoms_zero_based": list(map(int, atoms_in_angle)),
        "names": [atoms[index].name for index in map(int, atoms_in_angle)],
        "angle_degrees": float(np.degrees(original)),
        "clipped_angle_degrees": float(np.degrees(adjusted)),
    } for atoms_in_angle, original, adjusted in zip(
        angles[saturated, :3], ordinary[saturated], clipped[saturated], strict=True,
    )]
    return {
        "description": "Reconstructing same-frame Amber angle energies with a cosine bound of ±0.999 reproduces the reported Amber gap.",
        "amber_minus_openmm_kj_mol": observed, "predicted_gap_kj_mol": expected,
        "residual_kj_mol": observed - expected, "affected_angles": affected,
    }


def run_energy_parity(
    exports_dir: Path, output_dir: Path, *, gmx: Path | None = None, pmemd: Path | None = None,
    periodic: bool = False,
) -> dict:
    """Compare native exports using the isolated or periodic protocol."""
    if periodic:
        from .periodic_energy_parity import run_periodic_energy_parity

        return run_periodic_energy_parity(exports_dir, output_dir, gmx=gmx, pmemd=pmemd)
    exports, output = Path(exports_dir).resolve(), Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="native-", dir=output))
    path = output / "energy-parity.json"
    report = {
        "schema_version": 1, "passed": False, "status": "blocked", "report": str(path),
        "exports": str(exports), "native_artifacts": str(work), "engines": {}, "terms": {},
        "reasons": [], "unmatched_terms": {}, "energy_unit": "kJ/mol",
        "hamiltonian": {"boundary": "isolated", "electrostatics": "complete direct Coulomb",
                        "van_der_waals": "complete direct Lennard-Jones, including exported pair overrides",
                        "outside_scope": ["production PME, switching and dispersion corrections", "forces",
                                          "integration, constraints during dynamics and pressure"]},
        "comparison_tolerance": {"absolute_kj_mol": ABS_TOL_KJ, "relative": REL_TOL,
                                 "basis": "native output precision and Amber charge conversion"},
    }
    try:
        topology, system, gro, reference = _load_inputs(exports, report)
        report.update(forcefield=topology.get("forcefield"), water_model=topology.get("water_model"),
                      topology_features={key: len(topology.get(key, [])) for key in (
                          "cmaps", "nonbonded_exceptions", "nonbonded_pair_overrides", "urey_bradleys",
                          "harmonic_impropers", "virtual_sites", "constraints", "coordination_pairs",
                      )})
        engines, unmatched = report["engines"], report["unmatched_terms"]
        engines["openmm"], coordinates, unmatched["openmm"] = _openmm(system, reference, topology)
        if unmatched["openmm"]:
            raise ValueError("OpenMM contains forces outside the compared additive Hamiltonian")
        # A cutoff beyond the full molecular span and a box larger than twice the cutoff
        # make the GROMACS Verlet calculation equivalent to the isolated calculation.
        cutoff = math.ceil(max(1.0, float(np.linalg.norm(np.ptp(coordinates, axis=0))) + 0.1) * 10) / 10
        box = 2.5 * cutoff
        _write_frame(gro, coordinates, work, box)
        report["coordinates"] = {
            "atom_count": len(coordinates), "source": "topology-ir.json",
            "constraints_projected": system.getNumConstraints(),
            "virtual_sites_recomputed": len(topology.get("virtual_sites", [])),
            "max_displacement_nm": float(np.linalg.norm(coordinates - reference, axis=1).max()),
            "gromacs_frame_sha256": digest_file(work / "frame.gro"),
            "amber_frame_sha256": digest_file(work / "frame.rst7"),
            "gromacs_cutoff_nm": cutoff, "gromacs_box_length_nm": box,
        }
        from .simulation import gromacs_executable

        gmx_exe = gromacs_executable(gmx)
        if pmemd is None and (configured := configured_tool("amber")):
            pmemd = configured[0]
        sander = tool_path("ambertools") / "bin/sander"
        if pmemd is None and sander.is_file() and os.access(sander, os.X_OK):
            if topology.get("provenance", {}).get("zero_energy_amber_torsions_normalized"):
                pmemd = sander
                report["amber_selection"] = "Amber 26 Sander for native zero-periodicity 1-4 records"
            elif len(coordinates) >= 20_000:
                pmemd = sander
                report["amber_selection"] = "Amber 26 Sander for large isolated all-pairs checks"
        pmemd_exe = tool_path("amber", pmemd)
        validate_tool("amber", pmemd_exe)
        engines["gromacs"], unmatched["gromacs"] = _gromacs(gmx_exe, exports, work, cutoff)
        engines["amber"], unmatched["amber"] = _amber(pmemd_exe, exports, work, cutoff)
        if topology.get("forcefield") == "amber19sb":
            _standardize_amber_coulomb(engines["amber"])
        report["terms"] = _comparison(engines)
        if any(unmatched.values()):
            report["reasons"].append("engine output contains unmatched potential terms")
        else:
            failed = [name for name, result in report["terms"].items() if not result["passed"]]
            if failed:
                report["status"] = "failed"
                report["reasons"].extend(f"out of tolerance: {name}" for name in failed)
                if "angle_and_urey_bradley" in failed:
                    diagnosis = _amber_linear_angle_diagnostic(
                        exports / "system.prmtop", work / "frame.rst7", report["terms"]["angle_and_urey_bradley"],
                    )
                    if diagnosis is not None:
                        backend = engines["amber"]["backend"].lower()
                        report["diagnostics"] = {f"{backend}_near_linear_angles": diagnosis}
            else:
                report.update(status="passed", passed=True)
    except (OSError, RuntimeError, ValueError, KeyError, mm.OpenMMException, parmed.exceptions.ParmedError) as exc:
        report["reasons"].append(str(exc))
    write_json(path, report)
    return report
