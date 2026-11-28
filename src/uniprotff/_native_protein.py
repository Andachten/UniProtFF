"""Whole-protein assembly from the native Amber modified-residue libraries."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import gemmi
import numpy as np
from openmm import app, unit
from parmed.topologyobjects import CmapType

from ._d_alanine import FF19SB_D_RESIDUE_ALIASES, reflect_ff19sb_d_residues
from ._glycosylation import _amber_environment, _amber_model, _run_leap, _source_map
from ._topology_openmm import pair, parmed_structure
from .storage import digest_file

_CHROMOPHORE = {"CRO"}
# LEaP internal residue labels do not necessarily describe the wwPDB component
# of the same name. In particular AZF, CYF, CNX and S1P have unrelated CCD graphs.
_CORE = {"HYP": ("PRO", "HYP", 0)}
_MODIFIED = {
    "MSE": ("MET", "MSE", 0), "ALY": ("LYS", "ALY", 0),
    "4II": ("PHE", "AZF", 0), "4CF": ("PHE", "CYF", 0),
}
_PHOSPHORYLATED = {
    "PTR": ("TYR", "PTR", -2), "SEP": ("SER", "SEP", -2), "TPO": ("THR", "TPO", -2),
}
_GROUPS = {
    "leaprc.protein.ff19SB": _CORE,
    "leaprc.protein.ff19SB_modAA": _MODIFIED,
    "leaprc.phosaa19SB": _PHOSPHORYLATED,
}
_NATIVE = _CORE | _MODIFIED | _PHOSPHORYLATED
_CA = ("CA", ("N", "C", "CB"), "S")
_SIDECHAIN = {
    "HYP": ("CG", ("CB", "CD", "OD1"), "R"),
    "TPO": ("CB", ("CA", "OG1", "CG2"), "R"),
}
_SOURCE_FILES = {
    "leaprc.protein.ff19SB": ("parm/parm19.dat", "parm/frcmod.ff19SB", "lib/amino19.lib", "lib/aminoct12.lib", "lib/aminont12.lib"),
    "leaprc.water.opc": ("parm/frcmod.opc", "parm/frcmod.ionslm_126_opc", "lib/solvents.lib"),
    "leaprc.xFPchromophores": ("lib/xFPchromophores.lib", "parm/frcmod.xFPchromophores"),
    "leaprc.protein.ff19SB_modAA": ("lib/mod_amino19.lib", "parm/frcmod.ff19SBmodAA"),
    "leaprc.phosaa19SB": ("lib/phosaa19SB.lib", "parm/frcmod.phosaa19SB"),
}


def native_amber_residue_catalog() -> dict[str, dict]:
    return {
        code: {
            "parent": parent, "native_residue": native, "charge_e": charge,
            "stereocenters": [center[2] for center in _centers(code)],
            "ccd_url": f"https://www.rcsb.org/ligand/{code}",
            "topology_sources": [f"cmd/{recipe}", *_SOURCE_FILES[recipe]],
            "supported_placement": ["internal"],
        }
        for recipe, group in _GROUPS.items() for code, (parent, native, charge) in group.items()
    }


def has_native_amber_residues(topology: app.Topology) -> bool:
    return any(residue.name in _NATIVE or residue.name in _CHROMOPHORE for residue in topology.residues())


def _recipe(names: set[str]) -> list[str]:
    sources = ["leaprc.protein.ff19SB"]
    if _CHROMOPHORE & names:
        sources.append("leaprc.xFPchromophores")
    sources.extend(recipe for recipe, group in _GROUPS.items()
                   if group is not _CORE and names.intersection(group))
    sources.append("leaprc.water.opc")
    return sources


def _centers(code):
    sidechain = _SIDECHAIN.get(code)
    return (_CA, sidechain) if sidechain else (_CA,)


def _validate_modified_sites(topology, positions):
    coords = np.asarray(positions.value_in_unit(unit.angstrom))
    records = []
    for residue in topology.residues():
        code = residue.name
        if code not in _NATIVE:
            continue
        atoms = _atoms_in_residue(residue)
        label = f"{residue.chain.id}:{residue.id}{residue.insertionCode} {code}"
        centers = []
        for center, neighbors, cip in _centers(code):
            if not {center, *neighbors} <= atoms.keys():
                raise ValueError(f"{label} has an unobserved solute heavy atom at its {center} stereocenter; try --repair")
            origin = coords[atoms[center].index]
            volume = float(np.linalg.det([coords[atoms[name].index] - origin for name in neighbors]))
            if not volume > 1.0:
                raise ValueError(f"{label} atoms do not realize the CCD {center} {cip} stereochemistry")
            centers.append({"center": center, "ordered_heavy_neighbors": list(neighbors),
                            "ccd_cip": cip, "signed_volume_angstrom3": volume})
        records.append({"chain": residue.chain.id, "residue": residue.id + residue.insertionCode,
                        "resname": code, "residue_index": residue.index,
                        "native_residue": _NATIVE[code][1], "stereocenters": centers})
    return records


def _atoms_in_residue(residue):
    return {atom.name: atom for atom in residue.atoms()}


def _cro_boundaries(topology, positions) -> list:
    xyz = np.asarray(positions.value_in_unit(unit.angstrom))
    links = {pair(first.index, second.index) for first, second in topology.bonds()}
    sites = []
    for chain in topology.chains():
        residues = list(chain.residues())
        for index, residue in enumerate(residues):
            if residue.name != "CRO":
                continue
            if index in (0, len(residues) - 1):
                raise ValueError(f"{chain.id}:{residue.id}: CRO requires both native peptide boundaries")
            before, after = residues[index - 1], residues[index + 1]
            names = _atoms_in_residue(residue)
            boundaries = ((_atoms_in_residue(before).get("C"), names.get("N1")),
                          (names.get("C3"), _atoms_in_residue(after).get("N")))
            for first, second in boundaries:
                if first is None or second is None or np.linalg.norm(xyz[first.index] - xyz[second.index]) > 1.85:
                    raise ValueError(f"{chain.id}:{residue.id}: incomplete or discontinuous CRO backbone")
                key = pair(first.index, second.index)
                if key not in links:
                    topology.addBond(first, second)
                    links.add(key)
            sites.append((residue, boundaries))
    return sites


def _leap_input(topology: app.Topology, disulfides) -> app.Topology:
    """Separate peptide terminal recognition from neighboring ion and water records."""
    result = app.Topology()
    atoms = {}
    for original_chain in topology.chains():
        previous = None
        for residue in original_chain.residues():
            code = residue.name
            peptide = (code in _NATIVE or code in _CHROMOPHORE
                       or gemmi.find_tabulated_residue(code).is_amino_acid())
            if peptide != previous:
                chain = result.addChain()
            previous = peptide
            native_name = ("CYX" if residue in disulfides else _NATIVE[code][1] if code in _NATIVE else code)
            dest = result.addResidue(native_name, chain)
            for atom in residue.atoms():
                atoms[atom.index] = result.addAtom(atom.name, atom.element, dest, atom.id)
    result.setPeriodicBoxVectors(topology.getPeriodicBoxVectors())
    return result


def _link_recipe(topology) -> str:
    lines = ["m=loadPdb observed.pdb"]
    for first, second in topology.bonds():
        left, right = first.residue, second.residue
        if left == right:
            continue
        if left.chain == right.chain:
            if left.index > right.index:
                first, second = second, first
                left, right = right, left
            if right.index == left.index + 1 and first.name in {"C", "C3"} and second.name in {"N", "N1"}:
                continue
        # LEaP patches disulfides when the source names are CYX. Add exact links
        # explicitly so the result can be compared with the deposited graph.
        lines.append(f"bond m.{left.index + 1}.{first.name} m.{right.index + 1}.{second.name}")
    return "\n".join(lines) + "\n"


def _with_author_ids(ir, topology, mapped):
    result = app.Topology()
    atoms = {}
    author = list(topology.residues())
    author_chains = {}
    solvent = None
    for residue in ir.topology.residues():
        if residue.index < len(author):
            source = author[residue.index]
            if (chain := author_chains.get(source.chain.index)) is None:
                chain = result.addChain(source.chain.id)
                author_chains[source.chain.index] = chain
            dest = result.addResidue(source.name, chain, source.id, source.insertionCode)
        else:
            if solvent is None:
                used = {chain.id for chain in author_chains.values()}
                solvent = result.addChain(next(name for name in ("W", "SOL", "_solvent") if name not in used))
            dest = result.addResidue(residue.name, solvent, str(residue.index + 1))
        for atom in residue.atoms():
            atoms[atom.index] = result.addAtom(atom.name, atom.element, dest, atom.id)
    for bond in ir.topology.bonds():
        first, second = bond
        result.addBond(atoms[first.index], atoms[second.index], bond.type, bond.order)
    result.setPeriodicBoxVectors(ir.topology.getPeriodicBoxVectors())
    if [atom.index for atom in result.atoms()] != list(atoms) or any(
        atoms[target].residue.index != origin.residue.index
        for origin in topology.atoms() if (target := mapped.get(origin.index)) is not None
    ):
        raise ValueError("the native protein residue order does not preserve the author atom mapping")
    return result


_BACKBONE_FRAME = {"N", "CA", "C", "O", "OXT", "H", "HN", "H1", "H2", "H3"}


def _alpha_plane(residue, xyz):
    atoms = _atoms_in_residue(residue)
    if not {"N", "CA", "C"} <= atoms.keys():
        raise ValueError(f"{residue} has an unobserved solute heavy atom at the D-residue backbone")
    ca = xyz[atoms["CA"].index]
    normal = np.cross(xyz[atoms["N"].index] - ca, xyz[atoms["C"].index] - ca)
    magnitude = np.linalg.norm(normal)
    if magnitude < 0.5:
        raise ValueError(f"{residue} lacks a nondegenerate peptide backbone for D-residue hydrogen placement")
    return ca, normal / magnitude


def _place_native_d_hydrogens(work, amber, env, recipe, input_topology,
                              topology, positions, source_atoms, ir) -> int:
    # LEaP generates side-chain H around the L-template geometry. Complete an
    # L diagnostic structure, then map only new hydrogen coordinates back to D.
    d_sites = {
        atom.residue.index for atom in topology.atoms()
        if atom.name == "CA" and source_atoms.get(atom.id, {}).get("resname") in FF19SB_D_RESIDUE_ALIASES
    }
    if not d_sites:
        return 0
    original = np.asarray(positions.value_in_unit(unit.angstrom)).copy()
    observed = {(atom.residue.index, atom.name) for atom in topology.atoms()}
    for residue in topology.residues():
        if residue.index not in d_sites:
            continue
        ca, normal = _alpha_plane(residue, original)
        for atom in residue.atoms():
            if atom.name not in _BACKBONE_FRAME:
                original[atom.index] -= 2 * np.dot(original[atom.index] - ca, normal) * normal
    with (work / "observed.pdb").open("w") as handle:
        app.PDBFile.writeFile(input_topology, original * unit.angstrom, handle)
    prmtop, coordinates = _run_leap(work, amber, env, "", "d-hydrogen-parent", sources=recipe)
    parent = list(app.AmberPrmtopFile(str(prmtop)).topology.residues())
    if len(parent) != topology.getNumResidues():
        raise ValueError("the LEaP D-residue hydrogen reference has a different solute sequence")
    parent_xyz = np.asarray(app.AmberInpcrdFile(str(coordinates)).positions.value_in_unit(unit.angstrom))
    result = ir.positions_angstrom.copy()
    placed = 0
    for residue in ir.topology.residues():
        if residue.index not in d_sites:
            continue
        ca, _ = _alpha_plane(residue, result)
        parent_residue = parent[residue.index]
        parent_ca, normal = _alpha_plane(parent_residue, parent_xyz)
        parent_atoms = _atoms_in_residue(parent_residue)
        for atom in residue.atoms():
            if (atom.element != app.element.hydrogen or atom.name in _BACKBONE_FRAME
                    or (residue.index, atom.name) in observed):
                continue
            if atom.name not in parent_atoms:
                raise ValueError(f"{residue} lacks a LEaP hydrogen reference for {atom.name}")
            relative = parent_xyz[parent_atoms[atom.name].index] - parent_ca
            result[atom.index] = ca + relative - 2 * np.dot(relative, normal) * normal
            placed += 1
    ir.positions = result * unit.angstrom
    return placed


def _reflect_native_cmaps(native, reports):
    # Amber stores the grid from -180 degrees. Reflection is the same modular
    # index permutation as in the OpenMM grid, whose origin is zero degrees.
    expected = Counter()
    for report in reports:
        for item in report["cmap_terms"]:
            first, second = item["torsions_zero_based"]
            expected[(*first, second[-1])] += 1
    found = Counter()
    types = {}
    for term in native.cmaps:
        path = (term.atom1.idx, term.atom2.idx, term.atom3.idx, term.atom4.idx, term.atom5.idx)
        key = path if path in expected else path[::-1]
        if key not in expected:
            continue
        if term.type.resolution != 24:
            raise ValueError("Amber D-residue CMAP does not match the OpenMM ordered backbone grid")
        found[key] += 1
        if term.type.idx not in types:
            size = term.type.resolution
            grid = np.asarray(list(term.type.grid)).reshape(size, size)
            opposite = -np.arange(size) % size
            reflected = grid[np.ix_(opposite, opposite)].ravel()
            types[term.type.idx] = CmapType(size, reflected.tolist())
            native.cmap_types.append(types[term.type.idx])
        term.type = types[term.type.idx]
    if found != expected:
        raise ValueError("Amber D-residue CMAP coverage does not match OpenMM")
    native.cmap_types.claim()
    native.remake_parm()


def assemble_amber_special(
    source, topology, positions, source_atoms, *,
    model_number, cutoff, padding, salt, neutralize, positive, negative,
    centers=(), coordination=(),
):
    amber, env = _amber_environment()
    deposited_waters = [residue for residue in topology.residues() if residue.name == "HOH"]
    if deposited_waters and padding is not None and not centers:
        model = app.Modeller(topology, positions)
        model.delete(deposited_waters)
        topology, positions = model.topology, model.positions
    residues = {residue.name for residue in topology.residues()}
    commands = _recipe(residues)
    cro = _cro_boundaries(topology, positions)
    modified_sites = _validate_modified_sites(topology, positions)
    metal_record = None
    # Explicit disulfide names are required by the Amber LEaP templates.
    disulfides = {atom.residue for first, second in topology.bonds()
                  if first.name == second.name == "SG" and first.residue != second.residue
                  for atom in (first, second)}
    data = amber / "dat" / "leap"
    sources = {name: digest_file(data / name) for cmd in commands
               for name in ("cmd/" + cmd, *_SOURCE_FILES[cmd]) if (data / name).is_file()}
    root = Path(__file__).resolve().parents[2] / "runs"
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".native-protein-", dir=root) as directory:
        work = Path(directory)
        input_topology = _leap_input(topology, disulfides)
        with (work / "observed.pdb").open("w") as handle:
            app.PDBFile.writeFile(input_topology, positions, handle)
        (work / "bonds.leap").write_text(_link_recipe(topology))
        recipe = "".join(f"source {cmd}\n" for cmd in commands)
        if centers:
            from ._metal_1264 import LJ_FILE, add_native_1264

            recipe += "loadAmberParams " + Path(LJ_FILE).name + "\n"
        ir, ir.native_amber, _, solute_charge = _amber_model(
            work, amber, env, topology.getNumResidues(), padding, salt, neutralize, positive, negative, cutoff,
            sources=recipe,
        )
        placed_d_hydrogens = _place_native_d_hydrogens(
            work, amber, env, recipe, input_topology, topology, positions, source_atoms, ir,
        )
        if centers:
            metal_record = add_native_1264(
                ir, centers, amber, work, cutoff, source=source, source_atoms=source_atoms,
            )
        ir.provenance["native_topology_sha256"] = next(
            digest for path, digest in ir.provenance.pop("inputs_sha256").items() if Path(path).suffix == ".prmtop"
        )
    original_to_native = {
        atom.index: (atom.residue.index, atom.name) for atom in topology.atoms()
        if atom.element is not None
    }
    mapped, _, offset = _source_map(topology, positions, ir, original_to_native, [], source_atoms)
    ir.topology = _with_author_ids(ir, topology, mapped)
    ir.source_atoms = {
        mapped[atom.index]: source_atoms[atom.id] for atom in topology.atoms()
        if atom.index in mapped and atom.id in source_atoms
    }
    if metal_record is not None:
        ir.provenance["metal_1264"] = metal_record
        ir.provenance["metal_sites"] = [dict(
            row, model="12-6-4", atom_index=row["native_atom_index"], donors=[], charge_e=row["formal_charge_e"],
        ) for row in metal_record["sites"]]
        ir.coordination_pairs = [pair(mapped[first], mapped[second]) for first, second in sorted(coordination)]
    d_residues = reflect_ff19sb_d_residues(
        ir.topology, ir.system, ir.positions, ir.source_atoms, ir.reference_types, ir.template_names,
    )
    if d_residues:
        _reflect_native_cmaps(ir.native_amber, d_residues)
    contextual_types = ir.reference_types.copy()
    for term in ir.structure.cmaps:
        for index in range(1, 6):
            atom = getattr(term, f"atom{index}")
            contextual_types[atom.idx] = f"{atom.type}:{atom.residue.idx}"
    if metal_record is None:
        ir.structure = parmed_structure(ir.topology, ir.system, ir.positions, contextual_types, set())
    reports = [{"chain": residue.chain.id, "residue": residue.id, "resname": residue.name,
                "state": "ground-state anionic phenolate", "template": "Amber xFP CRO",
                "connections": [{"atoms": [mapped[first.index], mapped[second.index]],
                                 "source": [source_atoms[first.id], source_atoms[second.id]]}
                                for first, second in boundaries]}
               for residue, boundaries in cro]
    ir.provenance.update({
        "source": str(source.resolve()), "source_sha256": digest_file(source), "model": model_number,
        "geometry_reference": "observed_atom_coordinates",
        "forcefield_xml": "AmberTools 26 " + " ".join(commands),
        "native_modified_protein": {"inputs_sha256": sources, "chromophores": reports,
                                    "solute_charge_e": solute_charge, "solute_translation_angstrom": offset,
                                    "modified_residues": sorted(residues.intersection(_NATIVE)),
                                    "residue_sites": modified_sites,
                                    "d_hydrogens_placed": placed_d_hydrogens},
        "d_residues": d_residues,
        "d_alanine": [site for site in d_residues if site["site"]["resname"] == "DAL"],
        "bonded_coordination": False, "ionic_strength_molar": salt,
        "expected_charge_e": 0 if padding is not None and neutralize else round(solute_charge),
        "solvation": {"padding_nm": padding, "ionic_strength_molar": salt, "neutralize": neutralize,
                      "replaced_input_waters": len(deposited_waters) if padding is not None and not centers else 0},
    })
    return ir
