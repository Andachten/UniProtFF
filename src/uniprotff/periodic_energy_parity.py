"""Same-frame periodic energy and force checks for native additive exports."""

from __future__ import annotations

import io
from itertools import combinations
import math
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import openmm as mm
import parmed
from openmm import unit
from parmed.amber import AmberAsciiRestart
from parmed.geometry import box_vectors_to_lengths_and_angles
from parmed.gromacs import GromacsGroFile
from scipy import fft, special
from scipy.io import netcdf_file

from ._periodic_openmm import (
    FRAME_SEED, FRAME_SIGMA_NM, constraint_groups, evaluate_openmm, periodic_openmm, tangent_forces,
)
from .energy_parity import ABS_TOL_KJ, GMX_TERMS, GROUPS, NUMBER, REL_TOL, _group, _load_inputs, _run
from .external_tools import configured_tool, tool_path, validate_tool
from .production_hamiltonian import (
    CHARMM_CUTOFF_NM, CHARMM_LJ_SWITCH_NM, check_periodic_cutoff, configure_openmm_charmm,
)
from .simulation import gromacs_executable, gromacs_nonbonded_settings, gromacs_version, read_tpr_parameters, settings
from .storage import digest_file, write_json
from .topology import normalize_forcefield

_RTOL = 1e-5
_ORDER = 5
_FINE_MESH_NM = 0.060
_COARSE_MESH_NM = 0.085
_AMBER_DT_PS = 1e-8
_FORCE_RMS_ABS = 0.05
_FORCE_MAX_ABS = 0.35
_FORCE_RMS_REL = 2e-5
_FORCE_MAX_REL = 5e-5

_GMX_PERIODIC_TERMS = {
    **GMX_TERMS, "coulomb": (*GMX_TERMS["coulomb"], "Coul. recip."),
    "lj": (*GMX_TERMS["lj"], "Disper. corr."),
}
_AMBER_PERIODIC_TERMS = {
    "bond": ("BOND",), "angle_and_urey_bradley": ("ANGLE", "UB"),
    "torsion_and_improper": ("DIHED", "IMP"), "cmap": ("CMAP",),
    "lj_14": ("1-4 NB", "1-4 VDW"), "coulomb_14": ("1-4 EEL",),
    "lj": ("VDWAALS",), "coulomb": ("EELEC", "EEL"),
}


def _mesh(box, spacing):
    return tuple(2 * fft.next_fast_len(math.ceil(length / (2 * spacing)), real=True)
                 for length in np.linalg.norm(box, axis=1))


def _box_values(box):
    lengths, angles = box_vectors_to_lengths_and_angles(*(unit.Quantity(row, unit.nanometer) for row in box))
    return [*lengths.value_in_unit(unit.angstrom), *angles.value_in_unit(unit.degree)]


def _write_gmx_frames(gro, frames, box, work):
    gro.box = _box_values(box)
    x, y, z = box
    box_line = " ".join(f"{v:.12f}" for v in (x[0], y[1], z[2], x[1], x[2], y[0], y[2], z[0], z[1]))
    with (work / "frames.gro").open("w") as stream:
        for index, frame in enumerate(frames):
            gro.coordinates = frame * 10
            buffer = io.StringIO()
            GromacsGroFile.write(gro, buffer, precision=8, combine="all")
            body = buffer.getvalue().splitlines()[1:-1]
            formatted = "\n".join([f"UniProtFF periodic frame t={index}", *body, box_line]) + "\n"
            stream.write(formatted)
            if index == 0:
                (work / "first.gro").write_text(formatted)


def _aligned_rows(file, count, columns):
    rows = np.loadtxt(file, ndmin=2)
    if (rows.shape != (count, columns + 1) or not np.isfinite(rows).all()
            or not np.allclose(rows[:, 0], np.arange(count), rtol=0, atol=1e-6)):
        raise ValueError(f"native frame times or finite values differ from the comparison schedule in {file}")
    return rows[:, 1:]


def _gmx_run(gmx, exports, frame_dir, work, family, cutoff, frames, grid=None):
    work.mkdir()
    native = grid is None
    staged = settings(family, {"nvt": 1, "npt": 1, "prod": 1}, 2026)["prod"]
    keep = ("cutoff-scheme", "pbc", "coulombtype", "rcoulomb", "fourierspacing", "pme-order",
            "ewald-rtol", "vdwtype", "rvdw", "vdw-modifier", "DispCorr", "rvdw-switch")
    mdp = {key: staged[key] for key in keep if key in staged}
    mdp.update(integrator="md", nsteps=0, continuation="yes", nstlist=10, rlist=cutoff,
               constraints="none", nstcalcenergy=1, nstenergy=1, nstfout=1,
               **{"comm-mode": "none", "verlet-buffer-tolerance": -1})
    if not native:
        mdp.update({"pme-order": _ORDER, "coulomb-modifier": "None", "DispCorr": "no",
                    **{f"fourier-n{axis}": value for axis, value in zip("xyz", grid, strict=True)}})
        if family == "ff19sb":
            mdp["vdw-modifier"] = "None"
    (work / "periodic.mdp").write_text("".join(f"{key} = {value}\n" for key, value in mdp.items()))
    _run(gmx, ["grompp", "-f", "periodic.mdp", "-c", frame_dir / "first.gro", "-p", exports / "system.top",
               "-o", "periodic.tpr", "-po", "effective.mdp"], work, "grompp.log")
    _run(gmx, ["mdrun", "-deffnm", "periodic", "-rerun", frame_dir / "frames.gro", "-reprod",
               "-ntmpi", "1", "-ntomp", "1", "-nb", "cpu", "-pme", "cpu"], work, "mdrun.log")
    dump = _run(gmx, ["dump", "-e", "periodic.edr"], work, "energy-terms.log")
    labels = dict((int(key), value) for key, value in re.findall(
        r"^\s*(\d+)\s+(\S.*?)\s+\(kJ/mol\)\s*$", dump.split("Av. Energy", 1)[0], re.MULTILINE,
    ))
    if not labels or "Potential" not in labels.values():
        raise ValueError("GROMACS periodic energy table is incomplete")
    ordered = [labels[key] for key in sorted(labels)]
    _run(gmx, ["energy", "-f", "periodic.edr", "-o", "energy.xvg", "-xvg", "none", "-dp"],
         work, "energy.log", input_text=" ".join(str(key + 1) for key in sorted(labels)) + "\n0\n")
    energies = _aligned_rows(work / "energy.xvg", len(frames), len(labels))
    unsupported = sorted(set(ordered) - {name for names in _GMX_PERIODIC_TERMS.values() for name in names})
    if unsupported:
        raise ValueError(f"GROMACS contains unmatched periodic energy terms {unsupported}")
    series = [_group(dict(zip(ordered, row, strict=True)), _GMX_PERIODIC_TERMS) for row in energies]
    _run(gmx, ["traj", "-s", "periodic.tpr", "-f", "periodic.trr", "-of", "forces.xvg", "-xvg", "none",
               "-fp"], work, "force.log", input_text="0\n")
    forces = _aligned_rows(work / "forces.xvg", len(frames), frames.shape[1] * 3).reshape(frames.shape)
    fields = read_tpr_parameters(gmx, work / "periodic.tpr", work / "native-tpr.mdp", work / "native-tpr.log")
    actual = gromacs_nonbonded_settings(fields)
    if not native:
        es, lj = actual["electrostatics"], actual["van_der_waals"]
        if (
            es["pme_grid"] != list(grid) or es["pme_order"] != _ORDER or es["method"] != "PME"
            or es["cutoff_nm"] != cutoff or es["ewald_rtol"] != _RTOL or es["modifier"] != "None"
            or lj["cutoff_nm"] != cutoff or lj["modifier"] != mdp["vdw-modifier"] or lj["dispersion_correction"]
            or lj["switch_nm"] != mdp.get("rvdw-switch")
        ):
            raise ValueError("GROMACS periodic rerun did not reproduce its planned nonbonded settings")
    return series, forces, {"path": work.name, "pme_grid": actual["electrostatics"]["pme_grid"],
                            "native_tpr_mdp": "native-tpr.mdp", "nonbonded": actual}


def _amber_path(family, pmemd):
    if pmemd is None and (configured := configured_tool("amber")):
        pmemd = configured[0]
    if pmemd is None and family == "charmm36m":
        sander = tool_path("ambertools") / "bin/sander"
        if sander.is_file():
            pmemd = sander
    executable = tool_path("amber", pmemd)
    validate_tool("amber", executable)
    return executable


def _amber_periodic_terms(text):
    states = re.split(r"(?m)^\s*NSTEP\s*=\s*\d+\s+TIME\(PS\)", text)
    if len(states) < 3:
        raise ValueError("Amber did not produce the same-frame energy evaluation")
    row = states[2].split("\n\n", 1)[0]
    fields = {name.upper(): float(value.replace("D", "E")) for name, value in re.findall(
        rf"([A-Za-z][A-Za-z0-9 -]*?|1-4 [A-Z]+)\s*=\s*({NUMBER})", row,
    )}
    groups = _group(fields, _AMBER_PERIODIC_TERMS, 4.184)
    needed = {"BOND", "ANGLE", "DIHED", "VDWAALS", "EPTOT"}
    if not needed <= fields.keys() or not {"EELEC", "EEL"} & fields.keys():
        raise ValueError("Amber periodic energy evaluation lacks required terms")
    groups["total"] = fields["EPTOT"] * 4.184
    if abs(math.fsum(groups[name] for name in GROUPS) - groups["total"]) > 0.01:
        raise ValueError("Amber periodic energy table contains unmatched potential terms")
    return groups


def _amber_frame(amber, exports, work, family, frame, box_values, cutoff, alpha, grid):
    work.mkdir()
    restart = AmberAsciiRestart(str(work / "frame.rst7"), "w", natom=len(frame), hasbox=True)
    try:
        restart.coordinates = frame * 10
        restart.box = box_values
    finally:
        restart.close()
    switch = f"fswitch={10 * CHARMM_LJ_SWITCH_NM:g}, " if family == "charmm36m" else ""
    (work / "single.in").write_text(
        "UniProtFF periodic force diagnostic\n &cntrl\n"
        f" imin=0, irest=0, ntx=1, nstlim=1, dt={_AMBER_DT_PS}, ntb=1, ntp=0,\n"
        " ntt=0, tempi=0, temp0=0, igb=0, ig=2026,\n"
        f" cut={10 * cutoff:g}, {switch}ntc=1, ntf=1, nscm=0, ntpr=1, ntwx=1, ntwf=1, ioutfm=1, iwrap=0,\n"
        " /\n &ewald\n"
        f" nfft1={grid[0]}, nfft2={grid[1]}, nfft3={grid[2]}, order={_ORDER},\n"
        f" ew_coeff={alpha / 10:.16g}, skinnb=0.0, vdwmeth=0,\n /\n"
    )
    _run(amber, ["-O", "-i", "single.in", "-o", "single.out", "-p", exports / "system.prmtop",
                 "-c", "frame.rst7", "-r", "end.rst7", "-x", "coordinates.nc", "-frc", "forces.nc",
                 "-inf", "single.info"], work, "driver.log")
    text = (work / "single.out").read_text()
    version = re.search(r"Amber\s+26\s+(PMEMD|SANDER)", text, re.IGNORECASE)
    realized = re.search(r"NFFT1\s*=\s*(\d+)\s+NFFT2\s*=\s*(\d+)\s+NFFT3\s*=\s*(\d+)", text)
    coefficient = re.search(rf"Ewald Coefficient\s*=\s*({NUMBER})", text)
    actual_cutoff = re.search(rf"(?m)^ +Cutoff\s*=\s*({NUMBER})", text)
    if (
        not version or not realized or tuple(map(int, realized.groups())) != grid or not coefficient
        or abs(float(coefficient[1]) - alpha / 10) > 5.1e-6
        or not actual_cutoff or abs(float(actual_cutoff[1]) - 10 * cutoff) > 5.1e-4
        or not re.search(rf"Interpolation order\s*=\s*{_ORDER}\b", text)
        or not re.search(r"(?m)^ +vdwmeth\s*=\s*0\b", text)
    ):
        raise ValueError("Amber 26 did not reproduce the planned periodic Ewald settings")
    with netcdf_file(work / "coordinates.nc", mmap=False) as nc:
        moved = np.asarray(nc.variables["coordinates"][:], dtype=float) / 10
        lengths = np.asarray(nc.variables["cell_lengths"][:], dtype=float)
        angles = np.asarray(nc.variables["cell_angles"][:], dtype=float)
    with netcdf_file(work / "forces.nc", mmap=False) as nc:
        forces = np.asarray(nc.variables["forces"][:], dtype=float) * 41.84
    if (
        moved.shape != (1, *frame.shape) or forces.shape != moved.shape or not np.isfinite(forces).all()
        or not np.allclose(lengths, box_values[:3], rtol=0, atol=1e-5)
        or not np.allclose(angles, box_values[3:], rtol=0, atol=1e-5)
        or not np.isfinite(moved).all()
    ):
        raise ValueError("Amber periodic force, coordinate or box output does not match the run plan")
    drift = float(np.linalg.norm(moved[0] - frame, axis=1).max())
    if drift > 1e-6:
        raise ValueError(f"Amber force snapshot deviates from the shared frame by {drift:g} nm")
    return _amber_periodic_terms(text), forces[0], version[1].upper(), drift


def _amber_run(amber, exports, work, family, frames, box, cutoff, alpha, grid):
    work.mkdir()
    box_values = _box_values(box)
    rows = [_amber_frame(amber, exports, work / f"frame-{i:02d}", family, frame, box_values, cutoff, alpha, grid)
            for i, frame in enumerate(frames)]
    return [row[0] for row in rows], np.asarray([row[1] for row in rows]), {
        "backend": rows[0][2], "max_observed_coordinate_delta_nm": max(row[3] for row in rows),
        "force_sample_method": "one native step from zero velocities with verified coordinates and box",
        "diagnostic_timestep_ps": _AMBER_DT_PS, "pme_grid": list(grid),
    }


def _force_stats(values, indices):
    norms = np.linalg.norm(values[indices], axis=1)
    worst = int(np.argmax(norms))
    return {"rms": float(np.sqrt(np.mean(norms**2))), "max": float(norms[worst]), "worst_atom_index": int(indices[worst])}


def _force_views(data, coordinates, masses, groups, indices):
    names = list(data)
    projected = {name: [] for name in names}
    for i, frame in enumerate(coordinates):
        tangent = tangent_forces([data[name][1][i] for name in names], frame, masses, groups)
        for name, array in zip(names, tangent, strict=True):
            if not np.isfinite(array).all():
                raise ValueError(f"nonfinite {name} periodic force")
            projected[name].append(array)
    return {name: np.asarray(arrays) for name, arrays in projected.items()}


def _pair_checks(energies, raw, tangent, refinement, noise, indices, names, same_hamiltonian):
    left, right = names
    compared_terms = (*GROUPS, "total") if same_hamiltonian else tuple(group for group in GROUPS if group != "lj")
    report = []
    for i, (a, b) in enumerate(zip(energies[left], energies[right], strict=True)):
        terms = {}
        for name in compared_terms:
            a_value, b_value = a[name], b[name]
            if not math.isfinite(a_value) or not math.isfinite(b_value):
                raise ValueError(f"nonfinite energy {name} in {left}/{right}")
            precision = max(noise[engine]["energy_kj_mol"][i][name] for engine in names)
            limit = ABS_TOL_KJ + REL_TOL * max(abs(a_value), abs(b_value)) + 3 * precision
            if name == "total":
                # Electrostatic and LJ terms can be much larger than their sum.
                limit = math.fsum(term["tolerance_kj_mol"] for term in terms.values())
            delta = abs(a_value - b_value)
            terms[name] = {"values_kj_mol": {left: a_value, right: b_value}, "delta_kj_mol": delta,
                           "tolerance_kj_mol": limit, "passed": delta <= limit}
        raw_error = _force_stats(raw[left][i] - raw[right][i], indices)
        projection_error = _force_stats(tangent[left][i] - tangent[right][i], indices)
        force = {"raw": raw_error, "constraint_tangent": projection_error, "passed": None}
        if same_hamiltonian:
            scales = [_force_stats(tangent[engine][i], indices) for engine in names]
            variation = [noise[engine]["constraint_tangent_kj_mol_nm"][i] for engine in names]
            rms_limit = (_FORCE_RMS_ABS + _FORCE_RMS_REL * max(s["rms"] for s in scales)
                         + 3 * max(s["rms"] for s in variation))
            scale = np.maximum(*(np.linalg.norm(tangent[engine][i][indices], axis=1) for engine in names))
            mesh_error = np.maximum(*(np.linalg.norm(refinement[engine][i][indices], axis=1) for engine in names))
            local_limits = _FORCE_MAX_ABS + _FORCE_MAX_REL * scale + 3 * mesh_error
            force_deltas = np.linalg.norm((tangent[left][i] - tangent[right][i])[indices], axis=1)
            normalized = force_deltas / local_limits
            worst = int(np.argmax(normalized))
            force.update(
                tolerance_kj_mol_nm={"rms": rms_limit, "at_worst_normalized_atom": float(local_limits[worst])},
                max_normalized_error=float(normalized[worst]), normalized_worst_atom_index=int(indices[worst]),
                passed=bool(projection_error["rms"] <= rms_limit and normalized[worst] <= 1),
            )
        row = {"frame": i, "energy_terms": terms, "forces_kj_mol_nm": force}
        if same_hamiltonian and i:
            relative = {engine: energies[engine][i]["total"] - energies[engine][0]["total"] for engine in names}
            spread = abs(relative[left] - relative[right])
            scale = math.fsum(max(abs(energies[engine][i][name] - energies[engine][0][name])
                                  for engine in names) for name in GROUPS)
            noise_bound = max(noise[engine]["energy_kj_mol"][i]["total"] + noise[engine]["energy_kj_mol"][0]["total"]
                              for engine in names)
            limit = ABS_TOL_KJ + REL_TOL * scale + 3 * noise_bound
            row["total_relative_to_first_frame"] = {
                "values_kj_mol": relative, "delta_kj_mol": spread,
                "tolerance_kj_mol": limit, "passed": spread <= limit,
            }
        report.append(row)
    passed = all(all(term["passed"] for term in row["energy_terms"].values())
                 and row["forces_kj_mol_nm"]["passed"] is not False
                 and row.get("total_relative_to_first_frame", {}).get("passed") is not False for row in report)
    return {"status": "failed" if not passed else "passed" if same_hamiltonian else "incompatible_hamiltonian",
            "common_terms_passed": passed, "same_lj_hamiltonian": same_hamiltonian, "frames": report}


def run_periodic_energy_parity(exports_dir, output_dir, *, gmx=None, pmemd=None):
    """Evaluate a shared periodic PME protocol and document engine coverage."""
    exports, output = Path(exports_dir).resolve(), Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="periodic-", dir=output))
    path = output / "energy-parity.json"
    report = {
        "schema_version": 1, "status": "blocked", "passed": False, "report": str(path), "scope": "periodic",
        "exports": str(exports), "native_artifacts": str(work), "energy_unit": "kJ/mol", "force_unit": "kJ/(mol nm)",
        "engines": {}, "comparisons": {}, "reasons": [],
        "hamiltonian": {"boundary": "periodic", "electrostatics": "PME", "pme_order": _ORDER, "ewald_rtol": _RTOL,
                        "energy_convention": "unshifted real-space Coulomb and no isotropic dispersion tail",
                        "constraints": "same constrained coordinates and mass-weighted tangent force comparison"},
        "comparison_tolerance": {
            "energy_absolute_kj_mol": ABS_TOL_KJ, "energy_relative": REL_TOL,
            "force_rms_absolute_kj_mol_nm": _FORCE_RMS_ABS, "force_rms_relative": _FORCE_RMS_REL,
            "force_max_absolute_kj_mol_nm": _FORCE_MAX_ABS, "force_max_relative": _FORCE_MAX_REL,
            "within_engine_mesh_refinement_multiplier": 3,
            "energy_total": "sum of component tolerances, including native charge conversion, with a separate check of each total-energy change from the first frame",
            "force_max_basis": "absolute floor plus each atom's magnitude and measured mesh sensitivity",
        },
    }
    errors = (OSError, RuntimeError, TypeError, ValueError, KeyError, mm.OpenMMException,
              parmed.exceptions.ParmedError, subprocess.SubprocessError, np.linalg.LinAlgError)
    try:
        topology, system, gro, reference = _load_inputs(exports, report)
        family = normalize_forcefield(topology["forcefield"])
        family = "ff19sb" if family == "amber19sb" else family
        if not system.usesPeriodicBoundaryConditions():
            raise ValueError("periodic parity requires a solvated periodic export")
        box = np.asarray(unit.Quantity(system.getDefaultPeriodicBoxVectors()).value_in_unit(unit.nanometer))
        cutoff = CHARMM_CUTOFF_NM if family == "charmm36m" else 1.0
        check_periodic_cutoff(box, cutoff)
        alpha = float(special.erfcinv(_RTOL) / cutoff)
        meshes = {"refined": _mesh(box, _FINE_MESH_NM), "coarse": _mesh(box, _COARSE_MESH_NM)}
        report.update(forcefield=family, water_model=topology["water_model"],
                      topology_features={key: len(topology.get(key, [])) for key in
                                         ("cmaps", "nonbonded_exceptions", "nonbonded_pair_overrides",
                                          "urey_bradleys", "virtual_sites", "constraints")})
        report["hamiltonian"].update(
            cutoff_nm=cutoff, ewald_coefficient_nm_inverse=alpha, meshes=meshes,
            van_der_waals="CHARMM force-switch" if family == "charmm36m" else "unshifted LJ cutoff",
            lj_switch_nm=CHARMM_LJ_SWITCH_NM if family == "charmm36m" else None,
        )
        masses = np.asarray([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(len(reference))])
        atoms = np.flatnonzero(masses > 0)
        virtual = [i for i in range(len(reference)) if system.isVirtualSite(i)]
        if len(atoms) + len(virtual) != len(reference) or not atoms.size:
            raise ValueError("periodic parity requires all massless particles to have a virtual-site mapping")
        groups = constraint_groups(system)
        refined = periodic_openmm(system, topology, family, box, cutoff, alpha, meshes["refined"])
        energies, forces, frames = evaluate_openmm(refined, reference, box)
        reference_data = {"openmm": (energies, forces)}
        coarse = periodic_openmm(system, topology, family, box, cutoff, alpha, meshes["coarse"])
        coarse_data = {"openmm": evaluate_openmm(coarse, reference, box, frames=frames)[:2]}
        _write_gmx_frames(gro, frames, box, work)
        report["coordinates"] = {
            "atom_count": len(reference), "frames": ["reference", "positive displacement", "negative displacement"],
            "source": "topology-ir.json", "nm_displacement_sigma": FRAME_SIGMA_NM, "displacement_seed": FRAME_SEED,
            "box_vectors_nm": box.tolist(), "gromacs_frames_sha256": digest_file(work / "frames.gro"),
            "virtual_site_indices": virtual, "virtual_site_mapping": "topology-ir.json/virtual_sites",
            "massive_atom_indices_base": 0, "massive_atom_count": len(atoms),
            "constraint_count": system.getNumConstraints(), "coordinate_max_delta_nm": float(
                np.linalg.norm(frames[0] - reference, axis=1).max()),
        }
        gmx = gromacs_executable(gmx)
        (work / "gromacs-version.log").write_text(gromacs_version(gmx))
        metadata = {}
        for label, destination in (("refined", reference_data), ("coarse", coarse_data)):
            e, f, metadata[label] = _gmx_run(gmx, exports, work, work / f"gromacs-{label}",
                                             family, cutoff, frames, meshes[label])
            destination["gromacs"] = e, f
        report["engines"].update(
            gromacs={"version": "2026.4", "executable": str(gmx), "status": "evaluated", **metadata},
            openmm={"version": mm.Platform.getOpenMMVersion(), "platform": "Reference", "status": "evaluated",
                    "pme_meshes": meshes, "pme_order": _ORDER},
        )
        native_e, native_f, native_settings = _gmx_run(
            gmx, exports, work, work / "gromacs-production-settings", family, cutoff, frames,
        )
        native_system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
        if family == "charmm36m":
            configure_openmm_charmm(native_system, box * unit.nanometer)
        native_integrator = mm.VerletIntegrator(0.002)
        native_context = mm.Context(native_system, native_integrator, mm.Platform.getPlatformByName("Reference"))
        native_context.setPeriodicBoxVectors(*(mm.Vec3(*row) for row in box))
        native_omm = []
        for frame in frames:
            native_context.setPositions(frame)
            state = native_context.getState(energy=True, forces=True)
            native_omm.append((state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                               state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)))
        del native_context, native_integrator
        report["production_settings_diagnostics"] = {
            "gromacs": dict(native_settings, energy_kj_mol=native_e),
            "openmm_total_energy_kj_mol": [row[0] for row in native_omm],
            "raw_massive_force_delta_kj_mol_nm": [
                _force_stats(native_f[i] - row[1], atoms) for i, row in enumerate(native_omm)],
            "scope": "engine-native nonbonded settings before protocol matching, including PME grid and energy reference differences",
        }
        try:
            amber = _amber_path(family, pmemd)
            amber_meta = {}
            for label, destination in (("refined", reference_data), ("coarse", coarse_data)):
                e, f, amber_meta[label] = _amber_run(amber, exports, work / f"amber-{label}", family,
                                                    frames, box, cutoff, alpha, meshes[label])
                destination["amber"] = e, f
            report["engines"]["amber"] = {"version": "26", "executable": str(amber), "status": "evaluated", **amber_meta}
        except errors as exc:
            reference_data.pop("amber", None)
            coarse_data.pop("amber", None)
            report["engines"]["amber"] = {"status": "unavailable", "reason": str(exc)}
            report["reasons"].append(f"Amber periodic evaluation unavailable: {exc}")

        tangent = _force_views(reference_data, frames, masses, groups, atoms)
        tangent_coarse = _force_views(coarse_data, frames, masses, groups, atoms)
        raw = {name: row[1] for name, row in reference_data.items()}
        energies = {name: row[0] for name, row in reference_data.items()}
        noise = {
            name: {
                "energy_kj_mol": [{key: abs(row[key] - other[key]) for key in row}
                                  for row, other in zip(data, coarse_data[name][0], strict=True)],
                "constraint_tangent_kj_mol_nm": [
                    _force_stats(a - b, atoms) for a, b in zip(tangent[name], tangent_coarse[name], strict=True)],
            }
            for name, data in energies.items()
        }
        report["mesh_refinement"] = noise
        refinement = {name: values - tangent_coarse[name] for name, values in tangent.items()}
        for names in combinations(sorted(reference_data), 2):
            same = family != "charmm36m" or "amber" not in names
            item = _pair_checks(energies, raw, tangent, refinement, noise, atoms, names, same)
            if not same:
                item["reason"] = "Amber 26 fswitch and the GROMACS/OpenMM force switch differ over 1.0–1.2 nm"
                item["out_of_scope"] = ["regular Lennard-Jones", "total potential", "force equivalence"]
            report["comparisons"]["/".join(names)] = item
        for name, series in energies.items():
            report["engines"][name]["refined_grouped_kj_mol"] = series
        artifact = work / "forces.npz"
        np.savez_compressed(artifact, positions_nm=frames, box_vectors_nm=box, massive_atom_indices=atoms,
                            **{f"{name}_native_kj_mol_nm": values for name, values in raw.items()},
                            **{f"{name}_constraint_tangent_kj_mol_nm": values for name, values in tangent.items()})
        report["forces"] = {"artifact": str(artifact.relative_to(output)), "sha256": digest_file(artifact),
                            "atom_index_base": 0, "native_arrays": "including raw virtual-site output",
                            "criterion": "massive atom forces after native virtual-site redistribution and constraint tangent projection"}
        subset = report["comparisons"]["gromacs/openmm"]["status"] == "passed"
        report["compatible_subset"] = {"engines": ["gromacs", "openmm"], "passed": subset}
        states = {item["status"] for item in report["comparisons"].values()}
        if "failed" in states:
            report["status"] = "failed"
            report["reasons"].extend(f"out of tolerance: {name}" for name, item in report["comparisons"].items()
                                     if item["status"] == "failed")
        elif "amber" not in reference_data or "incompatible_hamiltonian" in states:
            report["status"] = "partial"
            if family == "charmm36m" and "amber" in reference_data:
                report["reasons"].append("Amber 26 CHARMM force-switch coverage is limited to compatible energy terms")
        else:
            report.update(status="passed", passed=True)
    except errors as exc:
        report["reasons"].append(str(exc))
    write_json(path, report)
    return report
