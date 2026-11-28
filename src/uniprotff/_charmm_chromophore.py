"""Join the release-native CHARMM GFP chromophore to its protein backbone."""

from __future__ import annotations

import os
import re
import warnings
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import gemmi
import numpy as np
import openmm as mm
import parmed
from openmm import app, unit

from ._charmm_glycans import (
    _HISTIDINES, _ION_NAMES, _PackingNonbonded, _native_psf_system, _read_psf, _solvent_records,
)
from .storage import digest_file

_ROOT = Path(__file__).resolve().parents[2]
_NATIVE_NAMES = {"N1": "N", "C3": "C", "O3": "O"}
_RTF_IMPROPERS = (("C", "CA3", "+N", "O"), ("N", "-C", "CA1", "HN"))
_WATER = {"HOH", "WAT", "TIP3"}


def has_charmm_chromophore(topology: app.Topology) -> bool:
    return any(residue.name == "CRO" for residue in topology.residues())


def _native_files(work: Path) -> tuple[list[Path], list[Path]]:
    root = Path(os.environ.get("UNIPROTFF_CHARMM_TOPPAR", _ROOT / "downloads/forcefields/charmm-feb26/toppar"))
    protein_rtf, _, cgenff_rtf, _, modification_stream, water_stream = native = [
        root / name for name in ("top_all36_prot.rtf", "par_all36m_prot.prm", "top_all36_cgenff.rtf",
                                 "par_all36_cgenff.prm", "stream/prot/toppar_all36_prot_modify_res.str",
                                 "toppar_water_ions.str")
    ]
    for path in native:
        if not path.is_file():
            raise ValueError(f"CHARMM36m CRO parameter source missing at {path}")
    source = modification_stream.read_text(encoding="utf-8", errors="replace")
    cropped = re.search(r"(?ims)^RESI\s+CRO(?:\s|$).*?(?=^(?:RESI|PRES|END)\b)", source)
    if cropped is None:
        raise ValueError(f"CHARMM release does not contain a CRO topology at {modification_stream}")
    # Every supported upstream protein template already creates this peptide bond
    # with C +N. Listing both directions creates duplicate PSFGen angles.
    cro_topology = re.sub(r"(?im)^BOND\s+N\s+-C(?:\s*!.*)?[ \t]*$", "", cropped[0])
    cgenff_types = re.findall(r"(?im)^MASS\s+.*$", cgenff_rtf.read_text(encoding="utf-8", errors="replace"))
    cro_rtf = work / "cro.rtf"
    cro_rtf.write_text("* Native CRO and CGenFF atom types\n*\n36 1\n" + "\n".join(cgenff_types)
                       + "\n" + cro_topology + "\nEND\n", encoding="utf-8")
    water = water_stream.read_text(encoding="utf-8", errors="replace")
    water_definition = re.search(r"(?ims)^\s*read rtf[^\n]*\n(.*?)^END\s*$", water)
    if water_definition is None:
        raise ValueError(f"CHARMM release has no water and ion topology at {water_stream}")
    water_rtf = work / "water.rtf"
    water_rtf.write_text(water_definition[1] + "\nEND\n", encoding="utf-8")
    # The worker regenerates angles and dihedrals after applying all patches.
    # PSFGen 1.0.5 recognizes AUTO ANGLES DIHE without CHARMM's PATCH keyword.
    psfgen_protein_rtf = work / "protein.rtf"
    protein = protein_rtf.read_text(encoding="utf-8", errors="replace")
    psfgen_protein_rtf.write_text(re.sub(r"(?im)^(auto\w*\s+angles\s+dihe\w*)\s+patch\b", r"\1", protein),
                                encoding="utf-8")
    return native, [psfgen_protein_rtf, cro_rtf, water_rtf]


def _backbone(topology: app.Topology, residue_templates: dict) -> tuple[list, dict, list, list, list]:
    bonds = {frozenset((first.index, second.index)) for first, second in topology.bonds()}
    protein_segments = []
    predecessor = None
    address = {}
    solvent = []
    backbone_bonds = set()
    for residue in topology.residues():
        if residue.name in _WATER:
            solvent.append(residue)
            continue
        native_name = _HISTIDINES.get(residue.name, residue.name)
        if native_name not in residue_templates or (
            native_name != "CRO" and not gemmi.find_tabulated_residue(residue.name).is_amino_acid()
            and residue.name not in _HISTIDINES
        ):
            raise ValueError(f"no native CHARMM template for {residue.name} in a CRO-containing protein")
        names = {atom.name: atom.index for atom in residue.atoms()}
        n_name, c_name = ("N1", "C3") if residue.name == "CRO" else ("N", "C")
        linkage = frozenset((names.get(n_name), predecessor[1])) if predecessor else frozenset()
        if predecessor and predecessor[0] is residue.chain and linkage in bonds:
            backbone_bonds.add(linkage)
        else:
            protein_segments.append([])
        segment = f"P{len(protein_segments):03d}"
        number = str(residue.index + 1)
        protein_segments[-1].append((number, native_name, segment, residue))
        address[residue.index] = (segment, number)
        predecessor = (residue.chain, names.get(c_name))
    cro_sites, plans = [], []
    for residues in protein_segments:
        first, last = residues[0], residues[-1]
        first_patch = {"GLY": "GLYP", "PRO": "PROP"}.get(first[1], "NTER")
        plans.append((first[2], [entry[:3] for entry in residues], first_patch, "CTER", True))
        for index, entry in enumerate(residues):
            if entry[1] != "CRO":
                continue
            if not 0 < index < len(residues) - 1:
                raise ValueError(f"{entry[3]} lacks one or both observed backbone links C–N1 and C3–N")
            cro_sites.append((residues[index - 1][3], entry[3], residues[index + 1][3]))
    patches = []
    for first, second in topology.bonds():
        if first.residue is second.residue or frozenset((first.index, second.index)) in backbone_bonds:
            continue
        if first.name == second.name == "SG" and first.residue.name == second.residue.name == "CYS":
            patches.append(("DISU", (address[first.residue.index], address[second.residue.index])))
        else:
            raise ValueError(f"no native CHARMM patch for extra covalent attachment {first} – {second}")
    return plans, address, solvent, cro_sites, patches


def _water_plan(solvent: list, coordinates: np.ndarray) -> tuple[list, list, dict]:
    if not solvent:
        return [], [], {}
    water_top = app.Topology()
    chain = water_top.addChain()
    positions = []
    oxygen_indices = []
    for residue in solvent:
        atoms = [atom for atom in residue.atoms() if atom.element == app.element.oxygen]
        if len(atoms) != 1:
            raise ValueError(f"expected one observed oxygen for crystal water {residue}")
        water = water_top.addResidue("HOH", chain)
        water_top.addAtom("O", app.element.oxygen, water)
        positions.append(mm.Vec3(*coordinates[atoms[0].index]))
        oxygen_indices.append(atoms[0].index)
    model = app.Modeller(water_top, positions * unit.angstrom)
    model.addHydrogens(
        app.ForceField("charmm36_2024/water.xml"),
        platform=mm.Platform.getPlatformByName("Reference"),
    )
    segments, assigned_coordinates = _solvent_records(model, 0, "Na+", "Cl-")
    addresses = [(segment, number) for segment, residues, *_ in segments for number, *_ in residues]
    names = {atom_index: (segment, number, "OH2")
             for atom_index, (segment, number) in zip(oxygen_indices, addresses, strict=True)}
    return segments, assigned_coordinates, names


def _plan(topology: app.Topology, positions, parameters, rtf: list[Path]) -> tuple[dict, dict, list, dict]:
    segments, addresses, solvent, cro_sites, patches = _backbone(topology, parameters.residues)
    xyz = np.asarray(positions.value_in_unit(unit.angstrom))
    terminal_addresses = {(segment, residues[-1][0]) for segment, residues, *_ in segments}
    water_segments, water_coordinates, atom_names = _water_plan(solvent, xyz)
    existing_water_segments = len(water_segments)
    plan = {"topologies": list(map(str, rtf)), "segments": segments + water_segments,
            "patches": patches, "coordinates": water_coordinates}
    for atom in topology.atoms():
        if atom.element in {None, app.element.hydrogen} or atom.residue.index not in addresses:
            continue
        segment, number = addresses[atom.residue.index]
        name = atom.name
        if atom.residue.name == "CRO":
            name = _NATIVE_NAMES.get(name, name)
        elif atom.residue.name == "ILE" and name == "CD1":
            name = "CD"
        elif (segment, number) in terminal_addresses:
            name = {"O": "OT1", "OXT": "OT2"}.get(name, name)
        plan["coordinates"].append((segment, number, name, xyz[atom.index].tolist()))
        atom_names[atom.index] = (segment, number, name)
    for _, residue, _ in cro_sites:
        observed = {atom_names[atom.index][2] for atom in residue.atoms() if atom.index in atom_names}
        expected = {atom.name for atom in parameters.residues["CRO"].atoms
                    if parameters.atom_types_str[atom.type].atomic_number > 1}
        if observed != expected:
            raise ValueError(f"{residue} has an incompatible CRO heavy-atom set, missing {sorted(expected - observed)}, "
                             f"unexpected {sorted(observed - expected)}")
    return plan, atom_names, cro_sites, {"address": addresses, "water_segments": existing_water_segments}


def _additional_solvent(plan: dict, psf, parameters, padding, salt, neutralize, positive, negative, nwater_segments):
    if positive not in _ION_NAMES or negative not in _ION_NAMES:
        raise ValueError("requested ion lacks a native CHARMM water and ion parameter")
    modeller = app.Modeller(psf.topology, psf.positions)
    modeller.addSolvent(
        _PackingNonbonded(psf, parameters), model="tip3p",
        padding=padding * unit.nanometer, ionicStrength=salt * unit.molar,
        neutralize=neutralize, positiveIon=positive, negativeIon=negative,
    )
    water_segments, water_coordinates = _solvent_records(modeller, len(psf.residues), positive, negative)
    names = {segment[0]: f"W{nwater_segments + index:03d}" for index, segment in enumerate(water_segments)}
    plan["segments"].extend((names[segment], [(number, name, names[segment]) for number, name, _ in group],
                             first, last, polymer) for segment, group, first, last, polymer in water_segments)
    plan["coordinates"].extend((names[segment], number, name, point)
                               for segment, number, name, point in water_coordinates)
    return modeller.topology.getPeriodicBoxVectors()


def _mapped_atom_indices(psf, atom_names: dict, topology: app.Topology, positions) -> dict:
    lookup = {(atom.residue.segid, str(atom.residue.number), atom.name): atom.idx for atom in psf.atoms}
    missing = {label for label in atom_names.values() if label not in lookup}
    if missing:
        raise ValueError(f"PSFGen did not retain observed heavy atoms: {sorted(missing)[:8]}")
    indices = {old: lookup[label] for old, label in atom_names.items()}
    if len(set(indices.values())) != len(indices):
        raise ValueError("PSFGen did not preserve distinct mapped atoms")
    observed = np.asarray(positions.value_in_unit(unit.angstrom))
    native = psf.coordinates
    for old, new in indices.items():
        if np.linalg.norm(native[new] - observed[old]) > 0.0011:
            raise ValueError(f"PSFGen changed deposited heavy coordinates for {atom_names[old]}")
        native[new] = observed[old]
    psf.coordinates = native
    # Verify every input covalent edge that connects observed heavy atoms.
    edges = {frozenset((bond.atom1.idx, bond.atom2.idx)) for bond in psf.bonds}
    for first, second in topology.bonds():
        if first.index in indices and second.index in indices and frozenset(
            (indices[first.index], indices[second.index])
        ) not in edges:
            raise ValueError(f"native CHARMM assembly dropped the covalent connection {first} – {second}")
    lengths = np.asarray([np.linalg.norm(native[bond.atom1.idx] - native[bond.atom2.idx]) for bond in psf.bonds])
    if not np.isfinite(lengths).all() or np.any((lengths < 0.4) | (lengths > 4.0)):
        raise ValueError("PSFGen left collapsed or disconnected native bonded coordinates")
    return indices


def _site_evidence(psf, sites: list, addresses: dict, parameters) -> list[dict]:
    native_residues = {(r.segid, str(r.number)): r for r in psf.residues}
    actual_impropers = {
        tuple(getattr(term, f"atom{i}").idx for i in range(1, 5)): term for term in psf.impropers
    }
    cmap_residues = defaultdict(int)
    for term in psf.cmaps:
        cmap_residues[term.atom3.residue.idx] += 1
    reported = []
    for preceding, cro, following in sites:
        residue_chain = (preceding, cro, following)
        native = tuple(native_residues[addresses[residue.index]] for residue in residue_chain)
        atom_map = [{atom.name: atom for atom in residue.atoms} for residue in native]
        matches = []
        for record in _RTF_IMPROPERS:
            atoms = tuple(atom_map[0 if name[0] == "-" else 2 if name[0] == "+" else 1][name.lstrip("+-")]
                          for name in record)
            indices = tuple(atom.idx for atom in atoms)
            term = actual_impropers.get(indices) or actual_impropers.get(indices[::-1])
            reference = parameters.match_improper_type(*(atom.type for atom in atoms))
            if term is None or term.type != reference:
                raise ValueError(f"native CHARMM CRO improper {record} was lost or changed by PSFGen")
            matches.append({"rtf_atoms": record, "atom_indices": indices,
                            "force_kcal_mol_radian2": term.type.psi_k, "target_degrees": term.type.psi_eq})
        attachments = ((atom_map[0]["C"].idx, atom_map[1]["N"].idx),
                       (atom_map[1]["C"].idx, atom_map[2]["N"].idx))
        if not cmap_residues[native[0].idx] or not cmap_residues[native[2].idx]:
            raise ValueError(f"{cro} is missing a flanking parent CHARMM CMAP term")
        reported.append({
            "chain": cro.chain.id, "residue": cro.id, "name": "CRO",
            "state": "neutral phenol", "net_charge_e": sum(atom.charge for atom in native[1].atoms),
            "source_to_native_atom_names": _NATIVE_NAMES, "attachment_atom_indices": attachments,
            "native_cro_impropers": matches, "flanking_cmaps": [cmap_residues[r.idx] for r in (native[0], native[2])],
        })
    return reported


def _restore_protein_ids(psf, topology: app.Topology, addresses: dict) -> None:
    native = {(res.segid, str(res.number)): res for res in psf.residues}
    for residue in topology.residues():
        if address := addresses.get(residue.index):
            result = native[address]
            result.chain, result.number, result.insertion_code = residue.chain.id, int(residue.id), residue.insertionCode
    # ParmEd caches its OpenMM topology before solvent packing.
    if hasattr(psf, "_topology"):
        del psf._topology


def _crystal_ph(source: Path) -> float | None:
    if source.suffix.lower() in {".cif", ".mmcif"}:
        value = gemmi.cif.read_file(str(source)).sole_block().find_value("_exptl_crystal_grow.pH")
        if value is not None and not gemmi.cif.is_null(value):
            number = gemmi.cif.as_number(value)
            if np.isfinite(number):
                return float(number)
    return None


def assemble_charmm_chromophore(
    source: Path, topology: app.Topology, positions, source_records: dict, *,
    model_number: int, cutoff: float, padding: float | None, salt: float,
    neutralize: bool, positive: str, negative: str,
):
    from .topology import TopologyIR

    psfgen = Path(os.environ.get("UNIPROTFF_PSFGEN_PYTHON", _ROOT / ".local/psfgen-1.0.5/bin/python")).resolve()
    if not psfgen.is_file():
        raise ValueError(f"project-local PSFGen Python is missing at {psfgen}")
    with TemporaryDirectory(prefix="uniprotff-cro-") as temporary:
        work = Path(temporary)
        native, rtf = _native_files(work)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message='.*Ignoring "DELETE ACCE NE2".*',
                                    category=parmed.exceptions.ParameterWarning)
            # The unused CGenFF halogen templates carry these virtual lone pairs.
            warnings.filterwarnings("ignore", message="LONEPAIR type COLINEAR not supported.*",
                                    category=parmed.exceptions.ParameterWarning)
            parameters = parmed.charmm.CharmmParameterSet(*map(str, native))
        (work / "empty.pdb").write_text("END\n", encoding="utf-8")
        plan, atom_names, sites, numbers = _plan(topology, positions, parameters, rtf)
        psf = _read_psf(work, psfgen, plan, parameters)
        if padding is not None:
            _mapped_atom_indices(psf, atom_names, topology, positions)
            box = _additional_solvent(plan, psf, parameters, padding, salt, neutralize, positive, negative,
                                      numbers["water_segments"])
            psf = _read_psf(work, psfgen, plan, parameters)
            psf.box_vectors = box
        indices = _mapped_atom_indices(psf, atom_names, topology, positions)
        chromophores = _site_evidence(psf, sites, numbers["address"], parameters)
        _restore_protein_ids(psf, topology, numbers["address"])
        system = _native_psf_system(psf, cutoff)
        source_atoms = {indices[atom.index]: source_records[atom.id]
                        for atom in topology.atoms() if atom.index in indices and atom.id in source_records}
        added = defaultdict(int)
        for residue in psf.residues:
            if len(residue.atoms) == 1 and residue.atoms[0].idx not in source_atoms:
                added[residue.name] += 1
        charge = sum(atom.charge for atom in psf.atoms)
        provenance = {
            "source": str(source.resolve()), "source_sha256": digest_file(source), "model": model_number,
            "geometry_reference": "observed_atom_coordinates",
            "forcefield_xml": None, "water_and_ion_xml": None, "water_model": "CHARMM-modified TIP3P",
            "water_packing_template": "tip3p" if padding is not None else None,
            "coulomb14_scale": 1.0, "lj14_scale": 1.0,
            "explicit_gromacs_14": True,
            "expected_charge_e": 0 if padding is not None and neutralize else round(charge),
            "chromophore": {
                "builder": "PSFGen with release-native CHARMM36m CRO and CGenFF",
                "native_parameter_sha256": {str(path.resolve()): digest_file(path) for path in native},
                "sites": chromophores, "observed_heavy_atoms_mapped": len(source_atoms),
                "protein_protonation": "native standard fixed states",
                "crystallization_pH": _crystal_ph(source),
                "scope": "fixed-charge ground-state structure and dynamics",
            },
            "solvation": {"padding_nm": padding, "ionic_strength_molar": salt, "neutralize": neutralize,
                          "positive_ion": positive, "negative_ion": negative, "added_ions": dict(added)},
            "openmm": mm.__version__, "parmed": parmed.__version__,
        }
        return TopologyIR(
            psf.topology, system, psf.positions, psf, "charmm36m",
            [atom.type for atom in psf.atoms], [residue.name for residue in psf.residues],
            source_atoms, {}, [], provenance, [],
        )
