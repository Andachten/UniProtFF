"""Regress native CHARMM force switching and its production provenance."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import openmm as mm
from openmm import app, unit

from uniprotff._topology_openmm import nonbonded_force, read_charmm_lj
from uniprotff.openmm_production import _input_evidence, run_openmm_production
from uniprotff.production_hamiltonian import (
    CHARMM_CUTOFF_NM,
    CHARMM_LJ_SWITCH_NM,
    configure_openmm_charmm,
)
from uniprotff.simulation import command, settings
from uniprotff.storage import artifact_digests, read_json, write_json
from uniprotff.topology import assemble_topology


_ROOT = Path(__file__).resolve().parents[1]
_BOX = [[3, 0, 0], [0, 3, 0], [0, 0, 3]] * unit.nanometer
_SIGMA, _EPSILON = 0.41, 0.65


def _system(*, tabulated=False):
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*_BOX)
    force = mm.NonbondedForce()
    force.setNonbondedMethod(mm.NonbondedForce.PME)
    force.setCutoffDistance(CHARMM_CUTOFF_NM * unit.nanometer)
    for _ in range(2):
        system.addParticle(12)
        force.addParticle(0, _SIGMA, 0 if tabulated else _EPSILON)
    system.addForce(force)
    if tabulated:
        lj = mm.CustomNonbondedForce("acoef(type1,type2)/r^12-bcoef(type1,type2)/r^6")
        lj.setName("LennardJones")
        lj.addPerParticleParameter("type")
        for index in range(2):
            lj.addParticle([index])
        for name, inverse_power in (("acoef", 12), ("bcoef", 6)):
            diagonal = [4 * eps * sigma**inverse_power for sigma, eps in ((0.31, 0.45), (0.36, 0.5))]
            off_diagonal = 4 * _EPSILON * _SIGMA**inverse_power
            lj.addTabulatedFunction(
                name, mm.Discrete2DFunction(2, 2, [diagonal[0], off_diagonal, off_diagonal, diagonal[1]]),
            )
        lj.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        lj.setCutoffDistance(CHARMM_CUTOFF_NM * unit.nanometer)
        lj.setUseLongRangeCorrection(True)
        system.addForce(lj)
    return system


def _gro_frame(distance, time_ps):
    def atom(index, name, x):
        return f"{1:5d}{'LJ':<5s}{name:>5s}{index:5d}{x:13.8f}{0.5:13.8f}{0.5:13.8f}\n"
    return f"LJ t={time_ps}\n   2\n" + atom(1, "A", 0.5) + atom(2, "B", 0.5 + distance) + " 3 3 3\n"


def _numeric_rows(path):
    with path.open() as data:
        return np.loadtxt((row for row in data if not row.startswith(("#", "@"))), ndmin=2)


class CharmmProductionTests(unittest.TestCase):
    def test_native_force_switch_energy_and_force_with_nbfix(self):
        gmx = _ROOT / ".local/gromacs-2026.4/bin/gmx"
        if not gmx.is_file():
            self.skipTest("requires project GROMACS 2026.4")
        distances = (0.8, 0.999, 1.001, 1.05, 1.10, 1.19, 1.199, 1.201)
        with TemporaryDirectory() as temp:
            work = Path(temp)
            driver = work / "native.log"
            (work / "pair.gro").write_text(_gro_frame(distances[0], 0))
            (work / "frames.gro").write_text("".join(_gro_frame(x, i) for i, x in enumerate(distances)))
            (work / "pair.top").write_text(f"""[ defaults ]
1 2 no 1.0 1.0
[ atomtypes ]
A 12.0 0 A 0.31 0.45
B 12.0 0 A 0.36 0.50
[ nonbond_params ]
A B 1 {_SIGMA} {_EPSILON}
[ moleculetype ]
PAIR 1
[ atoms ]
1 A 1 LJ A 1 0 12.0
2 B 1 LJ B 2 0 12.0
[ system ]
Native LJ pair
[ molecules ]
PAIR 1
""")
            recipe = settings("charmm36m", {"nvt": 1, "npt": 1, "prod": 1}, 2026)["prod"]
            mdp = dict(
                integrator="md", nsteps=0, nstenergy=1, nstcalcenergy=1,
                nstfout=1, nstxout=1, pbc="xyz", rlist=CHARMM_CUTOFF_NM, nstlist=1,
                coulombtype="Cut-off", rcoulomb=CHARMM_CUTOFF_NM, constraints="none",
            )
            for key in ("cutoff-scheme", "vdwtype", "rvdw", "vdw-modifier", "rvdw-switch", "DispCorr"):
                mdp[key] = recipe[key]
            mdp["verlet-buffer-tolerance"] = -1
            (work / "pair.mdp").write_text("".join(f"{key} = {value}\n" for key, value in mdp.items()))
            command(gmx, ["grompp", "-f", "pair.mdp", "-c", "pair.gro", "-p", "pair.top", "-o", "pair.tpr"], work, driver)
            command(gmx, ["mdrun", "-deffnm", "pair", "-rerun", "frames.gro", "-ntmpi", "1", "-ntomp", "1",
                          "-nb", "cpu", "-pme", "cpu"], work, driver, env={**os.environ, "OMP_NUM_THREADS": "1"})
            command(gmx, ["energy", "-f", "pair.edr", "-o", "energy.xvg", "-dp"], work, driver, "LJ-(SR)\n0\n")
            command(gmx, ["traj", "-s", "pair.tpr", "-f", "pair.trr", "-of", "force.xvg", "-xvg", "none", "-fp"],
                    work, driver, "0\n")
            energy = _numeric_rows(work / "energy.xvg")[:, 1]
            force = _numeric_rows(work / "force.xvg")[:, 1:].reshape(-1, 2, 3)
        for tabulated in (True, False):
            with self.subTest(tabulated=tabulated):
                system = _system(tabulated=tabulated)
                configure_openmm_charmm(system, _BOX)
                integrator = mm.VerletIntegrator(0.002)
                context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
                openmm_energy, openmm_force = [], []
                for separation in distances:
                    context.setPositions([[0.5, 0.5, 0.5], [0.5 + separation, 0.5, 0.5]])
                    state = context.getState(energy=True, forces=True)
                    openmm_energy.append(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
                    openmm_force.append(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
                np.testing.assert_allclose(openmm_energy, energy, atol=3e-7, rtol=2e-5)
                np.testing.assert_allclose(openmm_force, force, atol=3e-7, rtol=2e-5)
                self.assertLess(openmm_force[3][0, 0], openmm_force[1][0, 0])
                self.assertEqual(openmm_energy[-1], 0)

    def test_periodic_cutoff_and_unswitched_lj_exceptions(self):
        system = _system()
        with self.assertRaisesRegex(ValueError, "box height .* cutoff"):
            configure_openmm_charmm(system, np.diag([3, 3, 2.4]) * unit.nanometer)
        electrostatics = nonbonded_force(system)
        electrostatics.addException(0, 1, 0, 0.36, 0.42)
        exception = electrostatics.getExceptionParameters(0)
        configure_openmm_charmm(system, _BOX)
        self.assertEqual(electrostatics.getExceptionParameters(0), exception)
        integrator = mm.VerletIntegrator(0.002)
        context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
        distance = 1.23
        context.setPositions([[0.5, 0, 0], [0.5 + distance, 0, 0]])
        v = context.getState(energy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        self.assertAlmostEqual(v, 4 * 0.42 * ((0.36 / distance)**12 - (0.36 / distance)**6), places=10)

    def test_solvated_tripeptide_keeps_native_tables_pairs_and_cmap(self):
        topology = assemble_topology(
            _ROOT / "tests/data/chemistry_ala_tripeptide.pdb",
            forcefield="charmm36m", solvent_padding_nm=1.35, ionic_strength_molar=0.15, cutoff_nm=1.2,
        )
        system = topology.system
        original = read_charmm_lj(system)
        self.assertTrue(original.pairs14)
        preserved = {i: mm.XmlSerializer.serialize(force) for i, force in enumerate(system.getForces())
                     if force.getName() == "LennardJones14" or isinstance(force, mm.CMAPTorsionForce)}
        self.assertTrue(any(isinstance(system.getForce(i), mm.CMAPTorsionForce) for i in preserved))
        box = topology.topology.getPeriodicBoxVectors()
        hamiltonian = configure_openmm_charmm(system, box)
        self.assertEqual(hamiltonian["van_der_waals"], {
            "method": "CutoffPeriodic", "modifier": "Force-switch", "cutoff_nm": CHARMM_CUTOFF_NM,
            "switch_nm": CHARMM_LJ_SWITCH_NM, "dispersion_correction": False,
        })
        dispersion = system.getForce(original.force_indices[0])
        for i, table in enumerate((original.a, original.b)):
            _, _, values = dispersion.getTabulatedFunction(i).getFunctionParameters()
            np.testing.assert_array_equal(np.asarray(values).reshape(table.shape), table)
        for i, previous in preserved.items():
            self.assertEqual(mm.XmlSerializer.serialize(system.getForce(i)), previous)
        integrator = mm.VerletIntegrator(0.002)
        context = mm.Context(system, integrator, mm.Platform.getPlatformByName("CPU"), {"Threads": "1"})
        context.setPositions(topology.positions)
        state = context.getState(energy=True, forces=True)
        self.assertTrue(np.isfinite(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)))
        self.assertTrue(np.isfinite(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)).all())

    def test_old_charmm_checkpoint_cannot_resume_with_new_protocol(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            exports, run = root / "exports", root / "md"
            exports.mkdir()
            run.mkdir()
            atoms = app.Topology()
            residue = atoms.addResidue("LJ", atoms.addChain())
            for name in ("A", "B"):
                atoms.addAtom(name, app.element.carbon, residue)
            atoms.setPeriodicBoxVectors(_BOX)
            with (exports / "system.cif").open("w") as stream:
                app.PDBxFile.writeFile(atoms, [[0.5, 0.5, 0.5], [1.4, 0.5, 0.5]] * unit.nanometer, stream)
            (exports / "system.xml").write_text(mm.XmlSerializer.serialize(_system(tabulated=True)))
            write_json(exports / "topology-ir.json", {
                "schema_version": 1, "forcefield": "charmm36m", "atoms": [{}, {}], "provenance": {},
            })
            names = ("system.xml", "system.cif", "topology-ir.json")
            previous = {
                "schema_version": 1, "engine": "OpenMM", "exports": "../exports",
                "artifact_sha256": artifact_digests(exports, names),
            }
            write_json(run / "plan.json", previous)
            (run / "equilibrated.cpt").write_text("old checkpoint")
            evidence, _, applied = _input_evidence(previous, run, exports)
            self.assertEqual(evidence["status"], "verified")
            self.assertEqual(applied["source"], "legacy OpenMM export XML")
            self.assertEqual(applied["van_der_waals"]["modifier"], "None")
            with self.assertRaisesRegex(ValueError, "previous Lennard-Jones protocol"):
                run_openmm_production(
                    exports, run, duration_ns=0.01, gpu=None, threads=1, seed=2026,
                    artifacts={"system": "system.xml", "coordinates_mmcif": "system.cif"},
                )
            self.assertEqual(read_json(run / "plan.json"), previous)
            self.assertEqual((run / "equilibrated.cpt").read_text(), "old checkpoint")
