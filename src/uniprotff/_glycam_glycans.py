"""Prepare a native GLYCAM06j-1 assembly for deposited sulfated GAGs."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from openmm import app, unit
from parmed.amber import AmberOFFLibrary

from ._glycan_graph import is_sugar
from ._sulfated_glycans import GAG_SUGARS


# GLYCAM position codes for pyranoses. Positions are acceptors, away from C1.
_LINKAGE_CODES = {
    "": "0", "2": "2", "3": "3", "4": "4", "6": "6",
    "23": "Z", "24": "Y", "26": "X", "34": "W", "36": "V", "46": "U",
    "234": "T", "236": "S", "246": "R", "346": "Q", "2346": "P",
}
_N_ACETYL_ATOMS = ("H1M", "H2M", "H3M", "CME", "O2N", "C2N")
_ATOM_ALIASES = {
    "BDP": {"O61": "O6A", "O62": "O6B"}, "GCU": {"O61": "O6A", "O62": "O6B"},
    "IDS": {"O61": "O6A", "O62": "O6B"},
    "NAG": {"C7": "C2N", "O7": "O2N", "C8": "CME"},
    "NDG": {"C7": "C2N", "O7": "O2N", "C8": "CME"},
}


@dataclass(frozen=True)
class PreparedGlycamGag:
    original_to_native: dict[int, tuple[int, str]]
    protein_residues: int
    residue_count: int
    expected_charge: int
    provenance: dict


def _templates(work, amber, env, names):
    from ._glycosylation import _AMBER_LEAP_SOURCES, _native_command

    (work / "gag-templates.leap").write_text(
        _AMBER_LEAP_SOURCES + "saveOff { " + " ".join(sorted(names)) + " } gag-templates.lib\nquit\n",
        encoding="utf-8",
    )
    log = _native_command(
        [str(amber / "bin/tleap"), "-f", "gag-templates.leap"], work, "gag-templates.log", env,
    )
    library = work / "gag-templates.lib"
    if not library.is_file():
        raise ValueError("LEaP could not read the GLYCAM GAG template library\n" + "\n".join(log.splitlines()[-8:]))
    available = AmberOFFLibrary.parse(str(library))
    if missing := names - available.keys():
        raise ValueError(f"GLYCAM06j-1 is missing the required native templates {', '.join(sorted(missing))}")
    return {name: {atom.name: atom for atom in available[name].atoms} for name in names}


def _sulfate_charge_delta(atoms, anchor_name, sulfate_charge, reducing_end_charge):
    """Apply the GLYCAM group-transfer prescription to the loaded templates."""
    atom_type = atoms[anchor_name].type
    if anchor_name == "N2":
        if atom_type != "Ng" or set(_N_ACETYL_ATOMS) - atoms.keys():
            raise ValueError("N-sulfation requires the native N-acetyl GLYCAM template")
        removed_group_charge = sum(atoms[name].charge for name in _N_ACETYL_ATOMS)
    else:
        if atom_type != "Os":
            raise ValueError(f"O-sulfation requires a substitutable GLYCAM oxygen at {anchor_name}")
        # Each substituted oxygen already has this modular charge contribution.
        removed_group_charge = -reducing_end_charge
    return -1.0 - sulfate_charge + removed_group_charge


def prepare_glycam_gag(work, topology, positions, links, modifications, amber, env):
    from ._glycosylation import _prepare

    positions_angstrom = np.asarray(positions.value_in_unit(unit.angstrom))
    glycans, protein = [], []
    for residue in topology.residues():
        if not is_sugar(residue.name):
            protein.append(residue)
        elif residue.name in GAG_SUGARS:
            glycans.append(residue)
        else:
            raise ValueError(f"no GLYCAM GAG template mapping for {residue.name} at {residue}")
    if any(link.kind != "glycosidic" for link in links):
        raise ValueError("the GLYCAM sulfation workflow requires native GAG linkages between sugar residues")
    protein_count = len(protein)
    scaffold_count = protein_count + len(glycans)
    if scaffold_count + len(modifications) + len(glycans) > 9999 or topology.getNumAtoms() > 99999:
        raise ValueError("the native GLYCAM preparation exceeds the LEaP PDB field limits")

    records, commands, atom_map, warnings = [], [], {}, []
    if protein:
        protein_dir = work / "protein"
        protein_dir.mkdir()
        solute = app.Modeller(topology, positions)
        solute.delete(glycans)
        prepared = _prepare(solute.topology, solute.positions, [], protein_dir, amber, env)
        if set(prepared.names) != set(range(protein_count)):
            raise ValueError("CPPTRAJ changed the protein residue count during GLYCAM GAG assembly")
        records = [
            f"{line}\n" for line in (protein_dir / "mapped.pdb").read_text(encoding="utf-8").splitlines()
            if line.startswith(("ATOM  ", "HETATM", "TER   "))
        ]
        commands.extend(prepared.bonds.values())
        warnings.extend(prepared.diagnostics)
        for index, residue in enumerate(protein):
            for atom in residue.atoms():
                if atom.element not in (None, app.element.hydrogen):
                    atom_map[atom.index] = (index, atom.name)

    occupied = defaultdict(set)
    for link in links:
        occupied[link.acceptor.residue.index].add(link.acceptor.name[1:])
    for anchor, _, modification in modifications:
        if modification.anchor != "N2":
            occupied[anchor.residue.index].add(anchor.name[1:])
    codes = {
        residue.index: _LINKAGE_CODES["".join(sorted(occupied[residue.index]))] + GAG_SUGARS[residue.name].glycam_stem
        for residue in glycans
    }
    templates = _templates(work, amber, env, {"ROH", "SO3", *codes.values()})
    for residue in glycans:
        name = codes[residue.index]
        substituted = {
            atom.name[1:] for atom in templates[name].values()
            if atom.name in {"O2", "O3", "O4", "O6"} and atom.type == "Os"
        }
        if substituted != occupied[residue.index]:
            raise ValueError(f"native GLYCAM {name} does not match the occupied oxygens of {residue}")
    sulfate_charge = sum(atom.charge for atom in templates["SO3"].values())
    cap_charge = sum(atom.charge for atom in templates["ROH"].values())
    atom_by_name = {residue.index: {a.name: a for a in residue.atoms()} for residue in glycans}
    scaffold_numbers = {residue.index: number for number, residue in enumerate(glycans, protein_count + 1)}
    donors = {link.donor.residue.index for link in links}
    removed = defaultdict(set)
    for _, sulfur, modification in modifications:
        removed[sulfur.residue.index].update((modification.sulfur, *modification.oxygens))

    def write_atom(atom, name, residue_name, number):
        x, y, z = positions_angstrom[atom.index]
        records.append(
            f"HETATM{atom.index + 1:5d} {name:^4s} {residue_name:>3s} G{number:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {atom.element.symbol:>2s}\n"
        )
        atom_map[atom.index] = (number - 1, name)

    variants, setup = {}, []
    for residue in glycans:
        native = codes[residue.index]
        label = native
        if residue.name == "SGN":
            if native not in variants:
                variant = f"Q{len(variants):02d}"
                variants[native] = variant
                setup.append(f"{variant} = copy {native}")
                setup.extend(f"remove {variant}.1 {variant}.1.{name}" for name in _N_ACETYL_ATOMS)
            label = variants[native]
        for atom in residue.atoms():
            if atom.element in (None, app.element.hydrogen) or atom.name in removed[residue.index] or atom.name == "O1":
                continue
            name = _ATOM_ALIASES.get(residue.name, {}).get(atom.name, atom.name)
            if name not in templates[native]:
                raise ValueError(f"no atom {name} in GLYCAM template {native} for observed atom {atom}")
            write_atom(atom, name, label, scaffold_numbers[residue.index])
        records.append("TER\n")

    for link in links:
        donor, receiver = (scaffold_numbers[atom.residue.index] for atom in (link.donor, link.acceptor))
        commands.append(f"bond m.{donor}.C1 m.{receiver}.{link.acceptor.name}")

    adjustments = []
    number = scaffold_count
    for anchor, sulfur, modification in modifications:
        number += 1
        identity = anchor.residue.index
        atoms = [sulfur, *(atom_by_name[identity][name] for name in modification.oxygens)]
        for atom, name in zip(atoms, ("S1", "O1", "O2", "O3"), strict=True):
            write_atom(atom, name, "SO3", number)
        records.append("TER\n")
        native = codes[identity]
        delta = _sulfate_charge_delta(templates[native], anchor.name, sulfate_charge, cap_charge)
        receiver = scaffold_numbers[identity]
        charge = templates[native][anchor.name].charge + delta
        commands.extend((
            f"bond m.{receiver}.{anchor.name} m.{number}.S1",
            f"set m.{receiver}.{anchor.name} charge {charge:.9f}",
        ))
        adjustments.append({
            "method": "GLYCAM06 group charge transfer", "template": native,
            "anchor": anchor.name, "base_charge_e": templates[native][anchor.name].charge,
            "delta_charge_e": delta, "charge_e": charge, "derivative": "SO3",
        })

    for residue in glycans:
        if residue.index in donors:
            continue
        number += 1
        write_atom(atom_by_name[residue.index]["O1"], "O1", "ROH", number)
        records.append("TER\n")
        commands.append(f"bond m.{scaffold_numbers[residue.index]}.C1 m.{number}.O1")

    expected_charge = -len(modifications) - sum(residue.name in {"IDS", "BDP", "GCU"} for residue in glycans)
    (work / "mapped.pdb").write_text("".join(records) + "END\n", encoding="utf-8")
    (work / "bonds.leap").write_text(
        "\n".join([*setup, "m = loadPdb mapped.pdb", *commands]) + "\n", encoding="utf-8",
    )
    return PreparedGlycamGag(atom_map, protein_count, number, expected_charge, {
        "sulfate_partial_charge_e": sulfate_charge, "reducing_end_unit_charge_e": cap_charge,
        "scaffold_templates": codes, "sulfation_charge_adjustments": adjustments,
        "diagnostics": warnings,
    })
