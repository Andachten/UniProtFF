"""Native CGenFF reference regression without external force-field downloads."""

from __future__ import annotations

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import openmm
from openmm import app

from uniprotff.fitting import fit_cluster
from uniprotff.references import read_cgenff_reference, write_cgenff_openmm_xml

_RTF = """* Synthetic four-carbon CHARMM topology for adapter regression
*
36 1
MASS 991 UFA 12.011 C
MASS 992 UFB 12.011 C
MASS 993 UFC 12.011 C
RESI UFG 0.00
GROUP
ATOM C1 UFA  0.12
ATOM C2 UFB  0.00
ATOM C3 UFB -0.02
ATOM C4 UFC -0.10
BOND C1 C2 C2 C3 C3 C4
END
"""
_PRM = """* Adapter exercise parameters in CHARMM units
*
BONDS
UFA UFB 180.00 1.50
UFB UFB 175.00 1.50
UFB UFC 180.00 1.50
ANGLES
UFA UFB UFB 40.00 110.00
UFB UFB UFC 40.00 110.00
DIHEDRALS
UFA UFB UFB UFC 0.10 1 0.00
NONBONDED NBXMOD 5 E14FAC 1.0
UFA 0.00 -0.12 1.85 0.00 -0.07 1.65
UFB 0.00 -0.10 1.75
UFC 0.00 -0.13 1.90
NBFIX
UFA UFC -0.26 3.90{pair14}
END
"""
_MAP = {str(index): ["UFG", f"C{index + 1}"] for index in range(4)}
_LXML = importlib.util.find_spec("lxml") is not None


def _chain_topology() -> app.Topology:
    topology = app.Topology()
    residue = topology.addResidue("UFG", topology.addChain())
    atoms = [topology.addAtom(f"C{i}", app.element.carbon, residue) for i in range(1, 5)]
    for first, second in zip(atoms, atoms[1:]):
        topology.addBond(first, second)
    return topology


class NativeReferenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _stream(self, pair14: str = "", water_nbfix: bool = False) -> Path:
        file = self.root / "reference.str"
        topology, parameters = _RTF, _PRM.format(pair14=pair14)
        if water_nbfix:
            topology = topology.replace("RESI", "MASS 994 OT 15.999 O\nRESI")
            parameters = parameters.replace("NBFIX", "OT 0.00 -0.25 1.80\nNBFIX").replace(
                "END", "UFA OT -0.45 3.65\nEND"
            )
        file.write_text(
            f"* Native stream adapter exercise\n*\nread rtf card append\n{topology}"
            f"read param card flex append\n{parameters}",
            encoding="ascii",
        )
        return file

    def test_native_stream_and_split_files_preserve_type_charge_lj_and_nbfix(self):
        file = self._stream(" -0.18 3.55")
        streamed = read_cgenff_reference(file, atom_templates=_MAP)
        topology, parameters = self.root / "reference.rtf", self.root / "reference.prm"
        topology.write_text(_RTF, encoding="ascii")
        parameters.write_text(_PRM.format(pair14=" -0.18 3.55"), encoding="ascii")
        split = read_cgenff_reference([parameters, topology], atom_templates=_MAP)
        self.assertEqual(streamed["nonbonded"], split["nonbonded"])
        self.assertEqual(streamed["nbfix"], split["nbfix"])
        self.assertEqual(streamed["source_files"][0]["sha256"], hashlib.sha256(file.read_bytes()).hexdigest())
        first = streamed["nonbonded"][0]
        self.assertEqual((first["template_residue"], first["template_atom"], first["type"]), ("UFG", "C1", "UFA"))
        self.assertAlmostEqual(first["charge_e"], 0.12)
        self.assertAlmostEqual(first["sigma_angstrom"], 2 * 1.85 / 2 ** (1 / 6))
        self.assertAlmostEqual(first["sigma_14_angstrom"], 2 * 1.65 / 2 ** (1 / 6))
        self.assertAlmostEqual(first["epsilon_14_kcal_mol"], 0.07)
        pair = streamed["nbfix"][0]
        self.assertAlmostEqual(pair["sigma_angstrom"], 3.90 / 2 ** (1 / 6))
        self.assertAlmostEqual(pair["sigma_14_angstrom"], 3.55 / 2 ** (1 / 6))
        self.assertAlmostEqual(pair["epsilon_14_kcal_mol"], 0.18)

        cluster = {
            "schema_version": 1,
            "charge": 0,
            "atoms": [{"element": "C", "position_angstrom": [i * 1.5, 0, 0]} for i in range(4)],
        }
        patch = fit_cluster(cluster, forcefield="charmm36m", reference=streamed)
        self.assertEqual(patch["nbfix"], streamed["nbfix"])
        self.assertEqual(patch["nonbonded"], streamed["nonbonded"])
        self.assertEqual(patch["diagnostics"]["nonbonded"]["distinct_pair_14_requiring_native_representation"], [["UFA", "UFC"]])
        with self.assertRaisesRegex(ValueError, "does not uniquely define"):
            read_cgenff_reference(file, atom_templates={0: ["UFG", "C50"]})

    def test_xml_refuses_lossy_pair_14_override(self):
        file = self._stream(" -0.18 3.55")
        destination = self.root / "reference.xml"
        destination.write_text("existing output", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "cannot represent distinct pair 1–4 NBFIX"):
            write_cgenff_openmm_xml(file, destination, residue_names=["UFG"])
        self.assertEqual(destination.read_text(encoding="ascii"), "existing output")

    @unittest.skipUnless(_LXML, "ParmEd ffxml output requires lxml")
    def test_xml_retains_native_atom_14_data_and_nbfix_in_openmm(self):
        file = self._stream()
        destination = self.root / "reference.xml"
        report = write_cgenff_openmm_xml(file, destination, residue_names=["UFG"])
        self.assertEqual(report["residue_names"], ["UFG"])
        self.assertEqual(report["required_parent_classes"], [])
        native = read_cgenff_reference(file, atom_templates=_MAP)
        at = ElementTree.parse(destination).find("./LennardJonesForce/Atom[@class='UFA']")
        self.assertIsNotNone(at)
        self.assertAlmostEqual(float(at.get("sigma14")), native["nonbonded"][0]["sigma_14_angstrom"] / 10)
        self.assertAlmostEqual(float(at.get("epsilon14")), 4.184 * native["nonbonded"][0]["epsilon_14_kcal_mol"])

        ff = app.ForceField("charmm36_2024.xml", "charmm36_2024/water.xml", str(destination))
        system = ff.createSystem(_chain_topology(), nonbondedMethod=app.NoCutoff)
        pair_force, = [f for f in system.getForces() if isinstance(f, openmm.CustomBondForce) and f.getName() == "LennardJones14"]
        self.assertEqual(pair_force.getNumBonds(), 1)
        first, second, (sigma, epsilon) = pair_force.getBondParameters(0)
        self.assertEqual({first, second}, {0, 3})
        self.assertAlmostEqual(sigma, native["nbfix"][0]["sigma_14_angstrom"] / 10)
        self.assertAlmostEqual(epsilon, 4.184 * native["nbfix"][0]["epsilon_14_kcal_mol"])

    @unittest.skipUnless(_LXML, "ParmEd ffxml output requires lxml")
    def test_xml_requires_external_nbfix_partner_and_scopes_parent_lj(self):
        file = self._stream(water_nbfix=True)
        destination = self.root / "reference.xml"
        with self.assertRaisesRegex(ValueError, "parent OpenMM force field.*OT"):
            write_cgenff_openmm_xml(file, destination, residue_names=["UFG"])
        report = write_cgenff_openmm_xml(
            file, destination, residue_names=["UFG"], parent_classes=["OT"]
        )
        self.assertEqual(report["required_parent_classes"], ["OT"])
        xml = ElementTree.parse(destination)
        self.assertEqual(xml.findall("./LennardJonesForce/Atom[@class='OT']"), [])
        self.assertEqual(xml.findall("./NonbondedForce/Atom[@class='OT']"), [])
        self.assertEqual(len(xml.findall("./LennardJonesForce/NBFixPair[@class1='OT']")), 1)

        topology = _chain_topology()
        water = topology.addResidue("HOH", topology.addChain())
        oxygen = topology.addAtom("O", app.element.oxygen, water)
        for index in (1, 2):
            hydrogen = topology.addAtom(f"H{index}", app.element.hydrogen, water)
            topology.addBond(oxygen, hydrogen)
        ff = app.ForceField("charmm36_2024.xml", "charmm36_2024/water.xml", str(destination))
        system = ff.createSystem(topology, nonbondedMethod=app.NoCutoff)
        lj, = [force for force in system.getForces() if force.getName() == "LennardJones"]
        functions = {
            lj.getTabulatedFunctionName(i): lj.getTabulatedFunction(i).getFunctionParameters()
            for i in range(lj.getNumTabulatedFunctions())
        }
        first, second = (int(lj.getParticleParameters(i)[0]) for i in (0, oxygen.index))
        a, b = (table[2][first + table[0] * second] for table in (functions["acoef"], functions["bcoef"]))
        self.assertAlmostEqual((a / b) ** (1 / 6), 3.65 / 10 / 2 ** (1 / 6))
        self.assertAlmostEqual(b * b / (4 * a), 4.184 * 0.45)


if __name__ == "__main__":
    unittest.main()
