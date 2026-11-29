import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import openmm as mm
import parmed
from openmm import app, unit

from uniprotff.cluster import build_cluster
from uniprotff.cluster_identity import cluster_binding
from uniprotff.quality import evaluate_mm_surface
from uniprotff.topology import (
    _atom_key, _remove_closed_peptide_terminal_hydrogens,
    assemble_capped_cluster_topology, assemble_topology, export_topology,
)


DATA = Path(__file__).parent / "data"


def _energy(system, positions):
    integrator = mm.VerletIntegrator(0.001)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    try:
        context.setPositions(positions)
        context.computeVirtualSites()
        return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    finally:
        del context, integrator


class TopologyTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_closed_peptide_keeps_only_the_internal_nitrogen_hydrogen(self):
        for closed in (False, True):
            with self.subTest(closed=closed):
                topology = app.Topology()
                chain = topology.addChain()
                backbone = []
                for residue_name in ("GLY", "ALA"):
                    residue = topology.addResidue(residue_name, chain)
                    atoms = {
                        name: topology.addAtom(name, element, residue)
                        for name, element in (("N", app.element.nitrogen), ("CA", app.element.carbon),
                                              ("C", app.element.carbon), ("O", app.element.oxygen))
                    }
                    backbone.append(atoms)
                    if residue_name == "GLY":
                        for name in ("H", "H2", "H3"):
                            topology.addBond(atoms["N"], topology.addAtom(name, app.element.hydrogen, residue))
                n = backbone[0]["N"]
                topology.addBond(backbone[0]["C"], backbone[1]["N"])
                if closed:
                    topology.addBond(n, backbone[1]["C"])
                origin = {_atom_key(atom): atom.id for atom in topology.atoms()
                          if atom.name not in ("H2", "H3")}
                positions = unit.Quantity([mm.Vec3(0, 0, 0)] * topology.getNumAtoms(), unit.nanometer)
                modeller = app.Modeller(topology, positions)
                removed = _remove_closed_peptide_terminal_hydrogens(modeller, origin)
                self.assertEqual(removed, 2 if closed else 0)
                self.assertEqual(
                    {atom.name for atom in modeller.topology.atoms() if atom.element == app.element.hydrogen},
                    {"H"} if closed else {"H", "H2", "H3"},
                )
                has_closure = any(
                    {first.residue.index, second.residue.index} == {0, 1}
                    and any(atom.name == "N" and atom.residue.index == 0 for atom in (first, second))
                    for first, second in modeller.topology.bonds()
                )
                self.assertEqual(has_closure, closed)

    def test_native_water_models_and_portable_engine_files(self):
        for family, model, size, distance in (
            ("ff19sb", "OPC", 4, 0.87243313), ("charmm36m", "CHARMM-modified TIP3P", 3, 0.9572),
        ):
            with self.subTest(family=family):
                topology = assemble_topology(DATA / "water.pdb", forcefield=family, solvent_padding_nm=0.5)
                self.assertEqual(topology.provenance["water_model"], model)
                waters = list(topology.topology.residues())
                self.assertGreater(len(waters), 1)
                self.assertAlmostEqual(topology.charge_e, 0.0, places=6)
                self.assertEqual(topology.system.getNumConstraints(), 3 * len(waters))
                self.assertTrue(all(len(list(residue.atoms())) == size for residue in waters))
                oxygen, hydrogen = list(waters[0].atoms())[:2]
                xyz = topology.positions_angstrom
                self.assertAlmostEqual(np.linalg.norm(xyz[oxygen.index] - xyz[hydrogen.index]), distance, places=5)
                document = topology.to_dict()
                self.assertEqual(len(document["virtual_sites"]), len(waters) if family == "ff19sb" else 0)
                atom_type = document["atom_types"][document["atoms"][hydrogen.index]["type"]]
                if family == "charmm36m":
                    self.assertAlmostEqual(atom_type["epsilon_kcal_mol"], 0.046, places=5)

                out = self.root / family
                export_topology(topology, out)
                nested = self.root / f"moved-{family}"
                out.rename(nested)
                amber = parmed.amber.LoadParm(str(nested / "system.prmtop"), xyz=str(nested / "system.inpcrd"))
                gromacs = parmed.gromacs.GromacsTopologyFile(str(nested / "system.top"))
                exact = mm.XmlSerializer.deserialize((nested / "system.xml").read_text())
                self.assertEqual(len(amber.atoms), exact.getNumParticles())
                self.assertEqual(len(gromacs.atoms), exact.getNumParticles())
                self.assertTrue((nested / "system.itp").is_file())
                self.assertAlmostEqual(sum(atom.charge for atom in amber.atoms), 0.0, places=5)
                self.assertAlmostEqual(sum(atom.charge for atom in gromacs.atoms), 0.0, places=6)
                self.assertEqual(json.loads((nested / "topology-ir.json").read_text())["water_model"], model)

    def test_peptide_mapping_caps_and_numeric_energy_roundtrip(self):
        structure = DATA / "chemistry_ala_tripeptide.pdb"
        cluster = build_cluster(structure, chain_name="A", seqid="2")
        for family in ("ff19sb", "charmm36m"):
            with self.subTest(family=family):
                topology = assemble_topology(structure, forcefield=family, cluster=cluster)
                self.assertEqual(len(topology.cluster_atoms), sum(atom["role"] != "cap" for atom in cluster["atoms"]))
                self.assertGreater(len(topology.structure.cmaps), 0)
                exact_cluster = assemble_capped_cluster_topology(cluster, forcefield=family)
                self.assertEqual(len(exact_cluster.cluster_atoms), len(cluster["atoms"]))
                scan = {"geometries_angstrom": [[atom["position_angstrom"] for atom in cluster["atoms"]]]}
                self.assertTrue(np.isfinite(evaluate_mm_surface(exact_cluster, scan, cluster=cluster)).all())
                out = self.root / family
                export_topology(topology, out)
                models = (
                    parmed.amber.LoadParm(str(out / "system.prmtop")),
                    parmed.gromacs.GromacsTopologyFile(str(out / "system.top")),
                )
                native_energy = _energy(topology.system, topology.positions)
                for model in models:
                    self.assertEqual(len(model.cmaps), len(topology.structure.cmaps))
                    self.assertEqual(len(model.urey_bradleys), len(topology.structure.urey_bradleys))
                    self.assertEqual(len(model.impropers), len(topology.structure.impropers))
                    actual_energy = _energy(model.createSystem(nonbondedMethod=app.NoCutoff), topology.positions)
                    self.assertAlmostEqual(actual_energy, native_energy, delta=2e-5)

    def test_fitted_torsions_write_gromacs_multiple_terms(self):
        structure = DATA / "chemistry_ala_tripeptide.pdb"
        cluster = build_cluster(structure, chain_name="A", seqid="2")
        lookup = {atom["name"]: index for index, atom in enumerate(cluster["atoms"]) if atom["role"] == "core"}
        methyl_hydrogen = next(
            index for index, atom in enumerate(cluster["atoms"])
            if atom.get("parent_qm_index") == lookup["CB"] and atom["element"] == "H"
        )
        rotor = [lookup[name] for name in ("N", "CA", "CB")] + [methyl_hydrogen]
        parameters = {
            "schema_version": 1, "forcefield": "amber19sb", "water_model": "opc", "cluster_binding": cluster_binding(cluster),
            "torsions": [{
                "atoms": rotor,
                "terms": [
                    {"periodicity": 1, "phase_degrees": 0.0, "amplitude_kcal_mol": 0.2},
                    {"periodicity": 3, "phase_degrees": 180.0, "amplitude_kcal_mol": 0.1},
                ],
            }],
        }
        topology = assemble_topology(structure, cluster=cluster, parameters=parameters)
        out = self.root / "fitted"
        export_topology(topology, out)
        indices = tuple(topology.cluster_atoms[index] for index in rotor)
        expected = {indices, indices[::-1]}
        gromacs = parmed.gromacs.GromacsTopologyFile(str(out / "system.top"))
        matched = [
            term for term in gromacs.dihedrals
            if tuple(atom.idx for atom in (term.atom1, term.atom2, term.atom3, term.atom4)) in expected
        ]
        self.assertTrue(matched)
        self.assertTrue(all(term.funct == 9 for term in matched))
        actual = _energy(gromacs.createSystem(nonbondedMethod=app.NoCutoff), topology.positions)
        self.assertAlmostEqual(actual, _energy(topology.system, topology.positions), delta=2e-5)


if __name__ == "__main__":
    unittest.main()

