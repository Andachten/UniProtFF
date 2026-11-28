import json
import tempfile
import unittest
from pathlib import Path

from uniprotff.orca import OrcaSettings
from uniprotff.parameters import find_parameters
from uniprotff.storage import digest_file


class ParameterCatalogTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.template = self.root / "fixture.xml"
        self.template.write_text("<ForceField />")
        self.catalog = self.root / "catalog.json"
        self.structure = self.root / "reference.pdb"
        self.structure.write_text("END\n")
        self.row = {
            "id": "sample", "revision": 1, "forcefield": "ff19sb", "water_model": "OPC",
            "chemical_state": {"label": "neutral fixture", "net_charge_e": 0},
            "scope": {"kind": "site", "model": 1, "structure_sha256": digest_file(self.structure)},
            "source": {"description": "fixture"},
            "files": {"template": [{"path": self.template.name, "sha256": digest_file(self.template)}]},
        }

    def write_catalog(self):
        self.catalog.write_text(json.dumps({"schema_version": 1, "entries": [self.row]}))

    def test_site_and_content_hash_are_enforced(self):
        self.write_catalog()
        entry, = find_parameters(self.catalog, "sample", "ff19sb")
        self.assertEqual(entry.build_files(self.structure, 1)["template"], (self.template,))
        with self.assertRaisesRegex(ValueError, "registered structure and model"):
            entry.build_files(self.structure, 2)
        self.template.write_text("<ForceField>changed</ForceField>")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            entry.verify()

    def test_water_model_must_match(self):
        self.row["water_model"] = "CHARMM-modified TIP3P"
        self.write_catalog()
        with self.assertRaisesRegex(ValueError, "water model does not match"):
            find_parameters(self.catalog, "sample", "ff19sb")


class RelativisticOrcaTests(unittest.TestCase):
    def test_heavy_basis_resolution(self):
        ecp = OrcaSettings(2, 1, basis="def2-SVPD").relativity([78, 7, 1])
        self.assertEqual("def2-ECP", ecp["effective_core_potential"])
        actinide = OrcaSettings(
            4, 1, basis="DKH-TZVP", relativistic="dkh", element_basis={"Th": "SARC-DKH-TZVP"},
        )
        self.assertEqual("DKH2", actinide.relativity([90, 8, 1])["keyword"])
        with self.assertRaisesRegex(ValueError, "requires a compatible SARC basis override"):
            OrcaSettings(4, 1, basis="DKH-TZVP", relativistic="dkh").relativity([90, 8, 1])
