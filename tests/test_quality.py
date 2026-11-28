from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from openmm import app

from uniprotff.quality import compare_surfaces, run_quality_control
from uniprotff.topology import assemble_topology, with_positions


WATER = Path(__file__).parent / "data" / "water.pdb"


class QualityTests(unittest.TestCase):
    def test_short_nvt_produces_reusable_accepted_coordinates(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            for family in ("ff19sb", "charmm36m"):
                with self.subTest(family=family):
                    topology = assemble_topology(WATER, forcefield=family, solvent_padding_nm=0.5)
                    out = base / family
                    report = run_quality_control(topology, out, steps=3)
                    self.assertTrue(report["passed"])
                    self.assertEqual(report["simulation"]["equilibration_steps"], 3)
                    self.assertLessEqual(report["potential_energy_kcal_mol"]["minimized"], report["potential_energy_kcal_mol"]["initial"])
                    self.assertAlmostEqual(report["total_charge_e"]["actual"], 0.0)
                    cif = out / report["artifacts"]["equilibrated"]
                    updated = with_positions(topology, app.PDBxFile(str(cif)).positions)
                    self.assertEqual(updated.positions_angstrom.shape, topology.positions_angstrom.shape)
                    self.assertTrue(np.isfinite(updated.positions_angstrom).all())
                    self.assertFalse(np.allclose(updated.positions_angstrom, topology.positions_angstrom))

    def test_surface_comparison_removes_arbitrary_offsets(self):
        result = compare_surfaces([1.0, 2.0, 4.0], [3.0, 4.0, 6.0])
        self.assertAlmostEqual(result["pearson_r"], 1.0)
        self.assertAlmostEqual(result["relative_energy_rmse_kcal_mol"], 0.0)
        self.assertIsNone(compare_surfaces([1, 1], [2, 3])["pearson_r"])



class CoordinationQualityTests(unittest.TestCase):
    def test_nonbonded_metal_angle_drift_is_descriptive(self):
        from types import SimpleNamespace

        import numpy as np
        import openmm as mm
        from openmm import app
        from uniprotff.quality import _geometry_checks

        topology = app.Topology()
        chain = topology.addChain()
        metal = topology.addAtom("K", app.element.potassium, topology.addResidue("K", chain))
        donors = [topology.addAtom("O", app.element.oxygen, topology.addResidue("HOH", chain)) for _ in range(2)]
        ir = SimpleNamespace(topology=topology, system=mm.System(), provenance={}, source_atoms={},
                             coordination_pairs=[(0, 1), (0, 2)],
                             structure=SimpleNamespace(atoms=[
                                 SimpleNamespace(atomic_number=element) for element in (19, 8, 8)
                             ]))
        before = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        after = np.array([(0, 0, 0), (1, 0, 0), (-1, 0, 0)])
        result = _geometry_checks(ir, before, after)
        self.assertEqual(result["metal_angle_drift_degrees"]["max"], 90.0)
        self.assertEqual(result["bonded_metal_angle_drift_degrees"]["count"], 0)
        for donor in donors:
            topology.addBond(metal, donor)
        result = _geometry_checks(ir, before, after)
        self.assertEqual(result["bonded_metal_angle_drift_degrees"]["max"], 90.0)


if __name__ == "__main__":
    unittest.main()

