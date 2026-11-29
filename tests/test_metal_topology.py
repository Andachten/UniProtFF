from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import openmm as mm

from uniprotff._topology_openmm import exception_parameters, pair
from uniprotff.cluster_identity import cluster_binding
from uniprotff.topology import assemble_capped_cluster_topology, assemble_topology


def _fixture(directory):
    rows = [
        ("ZN", "ZNB", "Zn", (0.0, 0.0, 0.0)),
        ("CL", "CLB", "Cl", (2.3, 0.0, 0.0)),
        ("CL", "CLB", "Cl", (-1.15, 1.992, 0.0)),
        ("ZN", "ZN", "Zn", (6.0, 6.0, 6.0)),
    ]
    atoms, coordinates = [], []
    for number, (name, residue, element, xyz) in enumerate(rows, start=1):
        source = {"chain": "A", "residue": str(number), "resname": residue, "atom": name,
                  "model": 1, "model_atom_index": number, "altloc": None, "serial": number}
        atoms.append({"element": element, "name": name, "source": source, "position_angstrom": xyz, "role": "core"})
        xyz_fields = "".join(f"{value:8.3f}" for value in xyz)
        coordinates.append(f"HETATM{number:5d} {name:>4s} {residue:>3s} A{number:4d}    {xyz_fields}  1.00  0.00          {element.upper():>2s}")
    pdb = directory / "zncl2.pdb"
    pdb.write_text("\n".join([*coordinates, "CONECT    1    2    3", "END", ""]))
    cluster = {"schema_version": 1, "atoms": atoms, "charge": 2, "bonds": [
        {"atoms": [0, first], "kind": "coordination", "order": 1} for first in (1, 2)
    ]}
    parameters = {
        "schema_version": 1, "forcefield": "amber19sb", "water_model": "opc", "cluster_binding": cluster_binding(cluster),
        "metal_sites": [{"metal": 0, "donors": [1, 2], "charge_atoms": [0, 1, 2], "total_charge_e": 0,
                         "provenance": {"method": "orca", "hessian": "fixture.hess", "esp": "fixture.esp"}}],
        "charges": [{"atom": first, "charge_e": charge} for first, charge in enumerate((1, -0.5, -0.5))],
        # Synthetic numbers exercise the topology boundary, independent of the physical acceptance calculation.
        "bonds": [{"atoms": [0, first], "length_angstrom": 2.3, "k_kcal_mol_angstrom2": 100} for first in (1, 2)],
        "angles": [{"atoms": [1, 0, 2], "angle_degrees": 120, "k_kcal_mol_rad2": 20}],
    }
    return pdb, cluster, parameters


def _template(directory, *, native_bond=False):
    path = directory / "site.xml"
    bond = ('<HarmonicBondForce><Bond type1="ionslm_126_opc-Zn2+" type2="ionslm_126_opc-Cl-" '
            'length="0.31" k="1000"/></HarmonicBondForce>') if native_bond else ""
    path.write_text(f"""<ForceField><Residues>
      <Residue name="ZNB"><Atom name="ZN" type="ionslm_126_opc-Zn2+" charge="2"/>
      <ExternalBond atomName="ZN"/><ExternalBond atomName="ZN"/></Residue>
      <Residue name="CLB"><Atom name="CL" type="ionslm_126_opc-Cl-" charge="-1"/>
      <ExternalBond atomName="CL"/></Residue>
    </Residues>{bond}</ForceField>""")
    return path


class MetalModelTests(unittest.TestCase):
    def test_geometry_and_pdb_contacts_default_to_native_nonbonded(self):
        with TemporaryDirectory() as temporary:
            pdb, cluster, _ = _fixture(Path(temporary))
            topology = assemble_topology(pdb, cluster=cluster, add_hydrogens=False)
            self.assertEqual(topology.coordination_pairs, [(0, 1), (0, 2)])
            self.assertEqual(list(topology.topology.bonds()), [])
            self.assertEqual(exception_parameters(topology.system), {})
            self.assertEqual([site["model"] for site in topology.provenance["metal_sites"]], ["nonbonded", "nonbonded"])
            self.assertEqual(topology.provenance["metal_sites"][0]["charge_e"], 2.0)

    def test_bonded_override_applies_one_force_and_native_exclusions(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            pdb, cluster, parameters = _fixture(directory)
            for native_bond in (False, True):
                with self.subTest(native_bond=native_bond):
                    template = _template(directory, native_bond=native_bond)
                    topology = assemble_topology(
                        pdb, cluster=cluster, parameters=parameters, template_files=(template,),
                        add_hydrogens=False, metal_model="nonbonded", metal_site_models={1: "bonded"},
                    )
                    terms = {}
                    for force in topology.system.getForces():
                        if isinstance(force, mm.HarmonicBondForce):
                            for term in range(force.getNumBonds()):
                                first, second, equilibrium, _ = force.getBondParameters(term)
                                key = pair(first, second)
                                self.assertNotIn(key, terms)
                                terms[key] = equilibrium.value_in_unit(mm.unit.nanometer)
                    self.assertEqual(set(terms), {(0, 1), (0, 2)})
                    self.assertTrue(all(abs(value - 0.23) < 1e-10 for value in terms.values()))
                    self.assertEqual(len(topology.structure.bonds), 2)
                    self.assertFalse(topology.structure.urey_bradleys)
                    native = exception_parameters(topology.system)
                    self.assertEqual(set(native), {(0, 1), (0, 2), (1, 2)})
                    for charge_product, _, epsilon in native.values():
                        self.assertEqual((charge_product, epsilon), (0, 0))
                    self.assertEqual([site["model"] for site in topology.provenance["metal_sites"]], ["bonded", "nonbonded"])
                    self.assertEqual(topology.provenance["metal_sites"][0]["charge_e"], 1.0)
                    interleaved = deepcopy(cluster)
                    interleaved["atoms"][1]["source"]["chain"] = "B"
                    capped = assemble_capped_cluster_topology(
                        interleaved, parameters={**parameters, "cluster_binding": cluster_binding(interleaved)},
                        template_files=(template,),
                    )
                    self.assertEqual(len(capped.structure.bonds), 2)
                    self.assertEqual(capped.cluster_atoms, {0: 0, 1: 3, 2: 1, 3: 2})

    def test_bonded_requires_complete_parameters_and_explicit_model_selection(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            pdb, cluster, parameters = _fixture(directory)
            with self.assertRaisesRegex(ValueError, "requires explicitly mapped metal_sites"):
                assemble_topology(pdb, cluster=cluster, bond_coordination=True, add_hydrogens=False)
            with self.assertRaisesRegex(ValueError, "nonmetal or unselected"):
                assemble_topology(pdb, cluster=cluster, metal_site_models={2: "nonbonded"}, add_hydrogens=False)
            covalent = deepcopy(cluster)
            covalent["bonds"][0]["kind"] = "covalent"
            with self.assertRaisesRegex(ValueError, "requires explicitly mapped metal_sites"):
                assemble_topology(pdb, cluster=covalent, add_hydrogens=False)
            demoted = assemble_topology(pdb, cluster=covalent, metal_model="nonbonded", add_hydrogens=False)
            self.assertEqual(demoted.provenance["metal_sites"][0]["explicit_covalent_contacts"], 1)
            template = _template(directory)
            with self.assertRaisesRegex(ValueError, "conflicts with a bonded parameter declaration"):
                assemble_topology(pdb, cluster=cluster, parameters=parameters, metal_model="nonbonded", add_hydrogens=False)
            parameters["angles"].clear()
            with self.assertRaisesRegex(ValueError, "lacks a fitted term in angles"):
                assemble_topology(pdb, cluster=cluster, parameters=parameters, template_files=(template,), add_hydrogens=False)
