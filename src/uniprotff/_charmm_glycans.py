"""Build CHARMM36m glycopeptides from release-native RTF/PRM patches."""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import re
import warnings

import gemmi
import numpy as np
import openmm as mm
import parmed
from openmm import app, unit

from ._glycan_graph import is_sugar
from ._topology_openmm import KCAL_TO_KJ, _set_gromacs_angle_functions
from ._sulfated_glycans import GAG_SUGARS, SULFATED_SUGARS
from .storage import digest_file

_ROOT = Path(__file__).resolve().parents[2]
_CARB_TYPES = {"Y": "GLCNA", "V": "GALNA", "M": "MAN", "G": "GLC", "L": "GAL", "f": "FUC", "X": "XYL"}
_AXIAL_ACCEPTORS = {"AMAN": {"O2"}, "BMAN": {"O2"},
                    "AGAL": {"O4"}, "BGAL": {"O4"}, "AGALNA": {"O4"}, "BGALNA": {"O4"},
                    "AFUC": {"O4"}, "BFUC": {"O4"}, "AIDOA": {"O2", "O4"}}
_HISTIDINES = {"HID": "HSD", "HIE": "HSE", "HIP": "HSP", "HIS": "HSE"}
_ION_NAMES = {"Li+": "LIT", "Na+": "SOD", "K+": "POT", "Rb+": "RUB", "Cs+": "CES", "Cl-": "CLA"}


def _charmm_files(work):
    root = Path(os.environ.get("UNIPROTFF_CHARMM_TOPPAR", _ROOT / "downloads/forcefields/charmm-feb26/toppar")).resolve()
    native = [
        root / "top_all36_prot.rtf", root / "top_all36_carb.rtf",
        root / "par_all36m_prot.prm", root / "par_all36_carb.prm",
        root / "stream/carb/toppar_all36_carb_glycopeptide.str", root / "toppar_water_ions.str",
    ]
    for path in native:
        if not path.is_file():
            raise ValueError(f"CHARMM36m glycan parameter source missing at {path}")
    rtf = []
    for path in (native[0], native[1], native[4], native[5]):
        content = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix == ".str":
            content = re.search(r"(?ims)^\s*read rtf[^\n]*\n(.*?)^END\s*$", content)[1] + "\nEND\n"
        content = re.sub(r"(?im)^(auto\w*\s+angles\s+dihe\w*)\s+patch\b", r"\1", content)
        output = work / f"{path.stem}.rtf"
        output.write_text(content, encoding="utf-8")
        rtf.append(output)
    return native, rtf


def _segments(topology, prepared):
    from .topology import _bond_indices

    segments = []
    sugar_segment = []
    address = {}
    templates = {}
    backbone = _bond_indices(topology)
    previous_c = None
    previous_chain = None
    proteins = []
    for residue in topology.residues():
        idx, name = residue.index, residue.name
        residue_id = str(idx + 1)
        if is_sugar(name):
            if prepared is None:
                if name not in GAG_SUGARS:
                    raise ValueError(f"no compatible native residue mapping for {name} in a sulfated glycan")
                name = GAG_SUGARS[name].template
            else:
                glycam = prepared.names.get(idx, "")
                stem = _CARB_TYPES.get(glycam[1:2])
                if stem is None or glycam[2:3] not in {"A", "B"}:
                    raise ValueError(f"no validated CHARMM residue mapping for {name} ({glycam})")
                name = glycam[2] + stem
            segment = "GLYC"
            sugar_segment.append((residue_id, name, segment))
        else:
            if not gemmi.find_tabulated_residue(name).is_amino_acid() and name not in _HISTIDINES:
                raise ValueError(f"CHARMM glycan assembly has no compatible template for {residue}")
            ccd_name = prepared.names.get(idx, name) if prepared is not None else name
            name = _HISTIDINES.get(ccd_name, _HISTIDINES.get(name, name))
            names = {atom.name: atom.index for atom in residue.atoms()}
            n_atom = names.get("N")
            if previous_chain is not residue.chain or previous_c is None or n_atom is None or (
                min(previous_c, n_atom), max(previous_c, n_atom)
            ) not in backbone:
                proteins.append([])
            segment = f"P{len(proteins):03d}"
            proteins[-1].append((residue_id, name, segment))
            previous_chain, previous_c = residue.chain, names.get("C")
        address[idx] = (segment, residue_id)
        templates[idx] = name
    for protein in proteins:
        first = {"GLY": "GLYP", "PRO": "PROP"}.get(protein[0][1], "NTER")
        segments.append((protein[0][2], protein, first, "CTER", True))
    if sugar_segment:
        segments.append(("GLYC", sugar_segment, "none", "none", True))
    return segments, address, templates


def _patches(topology, links, address, templates):
    patches = []
    for link in links:
        donor, acceptor = link.donor.residue.index, link.acceptor.residue.index
        anomer = templates[donor][0]
        if link.kind == "N-linked":
            patch = "NGL" + anomer
        elif link.kind == "O-linked":
            patch = link.acceptor.residue.name[0] + "GP" + anomer
        else:
            position = link.acceptor.name[-1]
            orientation = "T" if position == "6" else "A" if link.acceptor.name in _AXIAL_ACCEPTORS.get(templates[acceptor], ()) else "B"
            patch = f"1{position}{anomer}{orientation}"
        patches.append((patch, (address[acceptor], address[donor])))
    for residue in topology.residues():
        if (sugar := SULFATED_SUGARS.get(residue.name)) is not None:
            patches.extend((modification.patch, (address[residue.index],)) for modification in sugar.sulfations)
    for first, second in topology.bonds():
        if first.residue is not second.residue and first.name == second.name == "SG":
            patches.append(("DISU", (address[first.residue.index], address[second.residue.index])))
    return patches


def _solute_coordinates(topology, positions, segments, address, templates, links):
    terminal = {residues[-1][0] for segment, residues, _, _, _ in segments if segment.startswith("P")}
    coords = []
    names = {}
    donors = {link.donor.residue.index for link in links}
    xyz = np.asarray(positions.value_in_unit(unit.angstrom))
    for atom in topology.atoms():
        if atom.element in (None, app.element.hydrogen) or atom.name == "O1" and atom.residue.index in donors:
            continue
        segment, residue_id = address[atom.residue.index]
        name = atom.name
        if segment == "GLYC" and atom.residue.name in GAG_SUGARS:
            name = GAG_SUGARS[atom.residue.name].aliases.get(name, name)
        if segment == "GLYC" and templates[atom.residue.index].endswith("NA"):
            name = {"N2": "N", "C7": "C", "O7": "O", "C8": "CT"}.get(name, name)
        elif atom.residue.name == "ILE" and name == "CD1":
            name = "CD"
        elif residue_id in terminal:
            name = {"O": "OT1", "OXT": "OT2"}.get(name, name)
        coords.append((segment, residue_id, name, xyz[atom.index].tolist()))
        names[atom.index] = (segment, residue_id, name)
    return coords, names


class _PackingNonbonded:
    """Supply native LJ radii and charges to OpenMM's solvent/ion placer."""

    def __init__(self, psf, parameters):
        self.solute = [(atom.charge, atom.sigma / 10, atom.epsilon * KCAL_TO_KJ) for atom in psf.atoms]
        self.water = {}
        for atom in parameters.residues["TIP3"].atoms:
            atom_type = parameters.atom_types_str[atom.type]
            self.water[atom.name] = (atom.charge, atom_type.sigma / 10, atom_type.epsilon * KCAL_TO_KJ)

    def createSystem(self, topology, **kwargs):
        system = mm.System()
        nonbonded = mm.NonbondedForce()
        for atom in topology.atoms():
            system.addParticle(0)
            if atom.index < len(self.solute):
                parameters = self.solute[atom.index]
            else:
                parameters = self.water[{"O": "OH2", "H1": "H1", "H2": "H2"}[atom.name]]
            nonbonded.addParticle(*parameters)
        system.addForce(nonbonded)
        return system


def _solvent_records(model, dry_residues, positive, negative):
    ion_names = {name.upper().rstrip("+-"): _ION_NAMES[name] for name in (positive, negative)}
    segments = defaultdict(list)
    xyz = np.asarray(model.positions.value_in_unit(unit.angstrom))
    coords = []
    for i, residue in enumerate(model.topology.residues()):
        if i < dry_residues:
            continue
        chunk, local = divmod(i - dry_residues, 9999)
        segment, number = f"W{chunk:03d}", str(local + 1)
        name = "TIP3" if residue.name == "HOH" else ion_names[residue.name.upper()]
        segments[segment].append((number, name, segment))
        for atom in residue.atoms():
            atom_name = ("OH2" if atom.name == "O" else atom.name) if name == "TIP3" else name
            coords.append((segment, number, atom_name, xyz[atom.index].tolist()))
    return [(segment, residues, "none", "none", False) for segment, residues in segments.items()], coords


def _read_psf(work, psfgen, plan, parameters):
    from ._glycosylation import _native_command

    (work / "psfgen-plan.json").write_text(json.dumps(plan), encoding="utf-8")
    result = _native_command(
        [str(psfgen), str(Path(__file__).with_name("_psfgen_worker.py"))], work, "psfgen.log",
    )
    if "ERROR!" in result or "failed to set" in result.lower():
        errors = [row.strip() for row in result.splitlines() if "ERROR!" in row or "failed to set" in row.lower()]
        raise ValueError("PSFGen could not apply the native CHARMM patches\n" + "\n".join(errors[-12:]))
    psf = parmed.load_file(str(work / "native.psf"))
    psf.load_parameters(parameters)
    pdb = app.PDBFile(str(work / "native.pdb"))
    psf.coordinates = pdb.getPositions(asNumpy=True)
    if len(psf.atoms) != len(psf.coordinates) or not np.isfinite(psf.coordinates).all():
        raise ValueError("PSFGen produced invalid coordinates for the CHARMM topology")
    return psf


def _normalize_nbfix(system):
    """Use the common coefficient representation for ParmEd's equivalent NBFIX force."""
    for force in system.getForces():
        if not isinstance(force, mm.CustomNonbondedForce):
            continue
        expression = "".join(force.getEnergyFunction().split()).rstrip(";")
        expected = "(a/r6)^2-b/r6;r6=r2*r2*r2;r2=r^2;a=acoef(type1,type2);b=bcoef(type1,type2)"
        if expression != expected:
            raise ValueError(f"unsupported native CHARMM nonbonded force {expression}")
        for i in range(force.getNumTabulatedFunctions()):
            if force.getTabulatedFunctionName(i) == "acoef":
                function = force.getTabulatedFunction(i)
                width, height, a = function.getFunctionParameters()
                function.setFunctionParameters(width, height, [x * x for x in a])
        force.setEnergyFunction("acoef(type1,type2)/r^12-bcoef(type1,type2)/r^6")
        force.setName("LennardJones")


def _native_psf_system(psf, cutoff):
    """Build OpenMM forces without merging away a typed native NBFIX pair."""
    atom_types = {id(atom.atom_type): atom.atom_type for atom in psf.atoms}.values()
    nbfix_diagonals = {(atom.rmin, abs(atom.epsilon)) for atom in atom_types if atom.nbfix}
    aliases = [atom for atom in atom_types
               if not atom.nbfix and (atom.rmin, abs(atom.epsilon)) in nbfix_diagonals]
    try:
        for atom in aliases:
            # ParmEd may merge a later NBFIX type into an earlier type that has
            # the same diagonal LJ terms and no NBFIX entries. An explicit self
            # pair at the normal mixing values preserves the two table indices.
            atom.add_nbfix(atom.name, 2 * atom.rmin, abs(atom.epsilon),
                           2 * atom.rmin_14, abs(atom.epsilon_14))
        system = psf.createSystem(
            nonbondedMethod=app.PME if psf.box is not None else app.NoCutoff,
            nonbondedCutoff=cutoff * unit.nanometer, constraints=None, rigidWater=True, flexibleConstraints=True,
        )
    finally:
        for atom in aliases:
            atom.nbfix.pop(atom.name, None)
    _normalize_nbfix(system)
    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setUseDispersionCorrection(False)
        elif isinstance(force, mm.CustomNonbondedForce):
            force.setUseLongRangeCorrection(False)
    _set_gromacs_angle_functions(psf)
    return system


def build_charmm_glycan(work, topology, positions, links, prepared, padding, salt, neutralize, positive, negative, cutoff):
    from .topology import TopologyIR

    psfgen = Path(os.environ.get("UNIPROTFF_PSFGEN_PYTHON", _ROOT / ".local/psfgen-1.0.5/bin/python")).resolve()
    if not psfgen.is_file():
        raise ValueError(f"project-local PSFGen Python is missing at {psfgen}")
    native, rtf = _charmm_files(work)
    (work / "empty.pdb").write_text("END\n", encoding="utf-8")
    segments, address, names = _segments(topology, prepared)
    coords, atom_names = _solute_coordinates(topology, positions, segments, address, names, links)
    patches = _patches(topology, links, address, names)
    plan = {"topologies": list(map(str, rtf)), "segments": segments, "patches": patches, "coordinates": coords}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message='.*Ignoring "DELETE ACCE NE2".*', category=parmed.exceptions.ParameterWarning)
        parameters = parmed.charmm.CharmmParameterSet(*map(str, native))
    psf = _read_psf(work, psfgen, plan, parameters)
    solute_charge = sum(atom.charge for atom in psf.atoms)
    if padding is not None:
        if positive not in _ION_NAMES or negative not in _ION_NAMES:
            raise ValueError("the native CHARMM water and ion release does not supply the requested monovalent ion")
        modeller = app.Modeller(psf.topology, psf.positions)
        modeller.addSolvent(
            _PackingNonbonded(psf, parameters), model="tip3p",
            padding=padding * unit.nanometer, ionicStrength=salt * unit.molar,
            neutralize=neutralize, positiveIon=positive, negativeIon=negative,
        )
        water_segments, water_coords = _solvent_records(modeller, len(psf.residues), positive, negative)
        plan["segments"] += water_segments
        plan["coordinates"] += water_coords
        psf = _read_psf(work, psfgen, plan, parameters)
        psf.box_vectors = modeller.topology.getPeriodicBoxVectors()
    system = _native_psf_system(psf, cutoff)
    native_residue_indices = {(r.segid, str(r.number)): r.idx for r in psf.residues}
    canonical = {i: (native_residue_indices[segment, residue], name)
                 for i, (segment, residue, name) in atom_names.items()}
    provenance = {
        "water_model": "CHARMM-modified TIP3P", "water_molecules": sum(r.name == "TIP3" for r in psf.residues),
    }
    ir = TopologyIR(
        psf.topology, system, psf.positions, psf, "charmm36m",
        [a.type for a in psf.atoms], [r.name for r in psf.residues], {}, {}, [], provenance, [],
    )
    return ir, canonical, {
        "builder": "PSFGen with CHARMM36m carbohydrate and glycopeptide patches",
        "inputs_sha256": {str(path): digest_file(path) for path in native},
        "templates": names, "patches": [name for name, _ in patches], "solute_charge_e": solute_charge,
    }
