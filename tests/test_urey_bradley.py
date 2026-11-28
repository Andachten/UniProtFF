"""A supplemental CGenFF generator must apply one copy of a native parent angle."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import openmm as mm
from openmm import app, unit

from uniprotff.topology import _load_forcefield


_PARENT = """<ForceField>
<AtomTypes>
  <Type name="X-C" class="CG" element="C" mass="12"/>
  <Type name="X-N" class="NG" element="N" mass="14"/>
  <Type name="X-O" class="OG" element="O" mass="16"/>
</AtomTypes>
<Residues>
  <Residue name="LIG">
    <Atom name="C" type="X-C"/><Atom name="N" type="X-N"/><Atom name="O" type="X-O"/>
    <Bond atomName1="C" atomName2="N"/><Bond atomName1="N" atomName2="O"/>
  </Residue>
</Residues>
<HarmonicAngleForce><Angle class1="CG" class2="NG" class3="OG" angle="1.9" k="100"/></HarmonicAngleForce>
<AmoebaUreyBradleyForce><UreyBradley class1="CG" class2="NG" class3="OG" d="0.22" k="2000"/></AmoebaUreyBradleyForce>
</ForceField>"""
_MATCHED = '<UreyBradley class1="OG" class2="NG" class3="CG" d="0.2200" k="2000.0"/>'
_TYPE_TERM = '<UreyBradley type1="X-C" type2="X-N" type3="X-O" d="0.23" k="3500"/>'


class UreyBradleyTemplateTests(unittest.TestCase):
    def _build(self, added_rows):
        with TemporaryDirectory() as location:
            path = Path(location)
            parent, water, addon = (path / name for name in ("parent.xml", "water.xml", "addon.xml"))
            parent.write_text(_PARENT, encoding="utf-8")
            water.write_text("<ForceField/>", encoding="utf-8")
            addon.write_text(
                f"<ForceField><AmoebaUreyBradleyForce>{added_rows}</AmoebaUreyBradleyForce></ForceField>",
                encoding="utf-8",
            )
            ff, diagnostics = _load_forcefield(parent, water, (addon,), "charmm36m")
            topology = app.Topology()
            residue = topology.addResidue("LIG", topology.addChain())
            first, center, last = (topology.addAtom(name, app.Element.getBySymbol(name), residue) for name in "CNO")
            topology.addBond(first, center)
            topology.addBond(center, last)
            system = ff.createSystem(topology, nonbondedMethod=app.NoCutoff, constraints=None)
            urey_strengths = []
            for force in system.getForces():
                if isinstance(force, mm.HarmonicBondForce):
                    for index in range(force.getNumBonds()):
                        i, j, _, k = force.getBondParameters(index)
                        if {i, j} == {0, 2}:
                            urey_strengths.append(k.value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2))
            return sorted(urey_strengths), diagnostics

    def test_equivalent_reversed_parent_class_avoids_a_doubled_force(self):
        native, _ = self._build("")
        strengths, diagnostics = self._build(_MATCHED)
        self.assertEqual(len(native), 1)
        self.assertGreater(native[0], 0)
        self.assertEqual(strengths, native)
        self.assertEqual(diagnostics[0]["removed_rows"], 1)

    def test_type_specific_and_distinct_class_definitions_remain(self):
        type_strengths, diagnostics = self._build(_MATCHED + _TYPE_TERM)
        self.assertEqual(len(type_strengths), 2)
        self.assertEqual(diagnostics[0]["removed_rows"], 1)
        strengths, diagnostics = self._build(_MATCHED.replace('k="2000.0"', 'k="3500.0"'))
        self.assertEqual(strengths, type_strengths)
        self.assertEqual(diagnostics, [])


if __name__ == "__main__":
    unittest.main()
