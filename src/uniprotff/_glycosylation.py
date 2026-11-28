"""Assemble deposited glycan links using force-field-native chemistry."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import parmed
from openmm import app, unit

from ._glycan_graph import is_sugar
from ._topology_openmm import pair
from .storage import digest_file
from ._sulfated_glycans import SULFATED_SUGARS, validate_gag_geometry

_ROOT = Path(__file__).resolve().parents[2]
_AMINO_ACCEP = {("ASN", "ND2"), ("SER", "OG"), ("THR", "OG1")}
_MONOVALENT_CATIONS = {"Li+", "Na+", "K+", "Rb+", "Cs+"}
_MONOVALENT_ANIONS = {"F-", "Cl-", "Br-", "I-"}
_LEAP_BOND = re.compile(r"bond m\.(\d+)\.(\S+) m\.(\d+)\.(\S+)")
_AMBER_LEAP_SOURCES = "source leaprc.protein.ff19SB\nsource leaprc.GLYCAM_06j-1\nsource leaprc.water.opc\n"


@dataclass(frozen=True)
class GlycanLink:
    donor: app.Atom
    acceptor: app.Atom

    @property
    def kind(self) -> str:
        if is_sugar(self.acceptor.residue.name):
            return "glycosidic"
        return "N-linked" if self.acceptor.name == "ND2" else "O-linked"


def glycan_links(topology: app.Topology) -> list[GlycanLink]:
    links = []
    for first, second in topology.bonds():
        if first.residue is second.residue:
            continue
        if not (is_sugar(first.residue.name) or is_sugar(second.residue.name)):
            continue
        for donor, acceptor in ((first, second), (second, first)):
            if donor.name == "C1" and is_sugar(donor.residue.name):
                if (acceptor.residue.name, acceptor.name) in _AMINO_ACCEP or (
                    is_sugar(acceptor.residue.name) and acceptor.name in {"O2", "O3", "O4", "O6"}
                ):
                    links.append(GlycanLink(donor, acceptor))
                    break
        else:
            raise ValueError(f"no validated carbohydrate linkage rule for {first} and {second}")
    return sorted(links, key=lambda link: link.donor.residue.index)


@dataclass(frozen=True)
class PreparedGlycan:
    names: dict[int, str]
    bonds: dict[frozenset, str]
    diagnostics: list[dict]


def _native_command(command, work, logfile, env=None):
    log_path = work / logfile
    with log_path.open("w", encoding="utf-8") as log:
        run = subprocess.run(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    output = log_path.read_text(encoding="utf-8", errors="replace")
    if run.returncode:
        lines = output.splitlines()
        trace = lines[:15] if lines and lines[0].startswith("Traceback") else []
        raise ValueError(
            f"{Path(command[0]).name} exited with {run.returncode} during native topology assembly\n"
            + "\n".join(trace + lines[-14:])
        )
    return output


def _amber_environment():
    amber = Path(os.environ.get("UNIPROTFF_AMBERTOOLS_HOME", _ROOT / ".local/ambertools-26")).resolve()
    for tool in ("tleap", "cpptraj"):
        if not (amber / "bin" / tool).is_file():
            raise ValueError(f"AmberTools 26 executable missing at {amber / 'bin' / tool}")
    env = {**os.environ, "AMBERHOME": str(amber)}
    cpptraj = amber / "AmberTools/src/cpptraj"
    if cpptraj.is_dir():
        env["CPPTRAJHOME"] = str(cpptraj)
    return amber, env


def _prepare(topology, positions, links, work, amber, env):
    with (work / "input.pdb").open("w", encoding="utf-8") as handle:
        app.PDBFile.writeFile(topology, positions, handle)
    (work / "prepare.in").write_text(
        "parm input.pdb\nloadcrd input.pdb name observed\n"
        "prepareforleap crdset observed name mapped pdbout mapped.pdb out bonds.leap "
        "leapunitname m nowat noh noc1search nosplitres determinesugarsby geometry\n",
        encoding="utf-8",
    )
    output = _native_command([str(amber / "bin/cpptraj"), "-i", "prepare.in"], work, "prepare.log", env)
    if not (work / "mapped.pdb").is_file() or not (work / "bonds.leap").is_file():
        raise ValueError("CPPTRAJ could not assign the deposited glycan linkages\n" + "\n".join(output.splitlines()[-14:]))
    names = {}
    for row in (work / "mapped.pdb").read_text().splitlines():
        if row.startswith(("ATOM  ", "HETATM")):
            names[int(row[22:26]) - 1] = row[17:20].strip()
    if not names:
        raise ValueError("CPPTRAJ produced no typed solute residues")
    bonds = {}
    for row in (work / "bonds.leap").read_text().splitlines():
        match = _LEAP_BOND.fullmatch(row.strip())
        if match:
            first, first_name, second, second_name = match.groups()
            bonds[frozenset(((int(first) - 1, first_name), (int(second) - 1, second_name)))] = row
    expected = {
        frozenset((atom.residue.index, atom.name) for atom in (link.donor, link.acceptor))
        for link in links
    }
    if expected - bonds.keys() or any(link.donor.residue.index not in names for link in links):
        raise ValueError("CPPTRAJ did not retain every explicit carbohydrate bond in the selected structure")
    warnings = [
        {"level": "warning", "code": "glycan_stereochemistry", "message": row.strip()}
        for row in output.splitlines()
        if "detected anomer type is" in row and "based on name" in row
    ]
    return PreparedGlycan(names, bonds, warnings)


def _run_leap(work, amber, env, extra, basename, *, sources=_AMBER_LEAP_SOURCES):
    recipe = (
        sources + "source bonds.leap\n" + extra + "check m\ncharge m\n"
        f"saveamberparm m {basename}.prmtop {basename}.inpcrd\nquit\n"
    )
    (work / f"{basename}.leap").write_text(recipe, encoding="utf-8")
    output = _native_command([str(amber / "bin/tleap"), "-f", f"{basename}.leap"], work, f"{basename}.log", env)
    result = work / f"{basename}.prmtop", work / f"{basename}.inpcrd"
    if not all(file.is_file() for file in result) or not re.search(r"Errors\s*=\s*0\b", output):
        noteworthy = [row.strip() for row in output.splitlines() if "Error" in row or "FATAL" in row or "does not have a type" in row]
        raise ValueError("AmberTools could not parameterize the solute\n" + "\n".join((noteworthy or output.splitlines())[-12:]))
    return result


def _amber_model(work, amber, env, residue_count, padding, salt, neutralize, positive, negative, cutoff, *,
                 sources=_AMBER_LEAP_SOURCES):
    from .native import read_amber_opc

    paths = _run_leap(work, amber, env, "", "dry", sources=sources)
    dry = parmed.load_file(str(paths[0]))
    if len(dry.residues) != residue_count:
        raise ValueError("LEaP changed the number of assembled solute residues")
    charge = sum(atom.charge for atom in dry.atoms)
    if padding is not None:
        solvate = f"solvatebox m OPCBOX {10 * padding:.8f}\n"
        paths = _run_leap(work, amber, env, solvate, "water", sources=sources)
        water_count = sum(r.name == "WAT" for r in parmed.load_file(str(paths[0])).residues)
        npos = max(0, -round(charge)) if neutralize else 0
        nneg = max(0, round(charge)) if neutralize else 0
        if abs(charge - round(charge)) > 2e-4:
            raise ValueError(f"Amber glycosylated solute has nonintegral charge {charge:.6g} e")
        pairs = int((water_count - npos - nneg) * salt / 55.4 + 0.5)
        ions = [(name, count + pairs) for name, count in ((positive, npos), (negative, nneg)) if count + pairs]
        if ions:
            if sum(count for _, count in ions) >= water_count:
                raise ValueError("requested ion count exceeds the available OPC water")
            ion_args = " ".join(f"{name} {count}" for name, count in ions)
            paths = _run_leap(work, amber, env, solvate + f"addIonsRand m {ion_args}\n", "solvated", sources=sources)
    ir = read_amber_opc(*paths, cutoff_nm=cutoff)
    typed = parmed.load_file(str(paths[0]))
    names = {i: r.name for i, r in enumerate(typed.residues[:residue_count])}
    return ir, typed, names, charge



def _amber_forcefield_sources(amber):
    directory = amber / "dat/leap"
    sources = [
        "cmd/leaprc.protein.ff19SB", "cmd/leaprc.GLYCAM_06j-1", "cmd/leaprc.water.opc",
        "parm/parm19.dat", "parm/frcmod.ff19SB", "parm/GLYCAM_06j.dat",
        "prep/GLYCAM_06j-1.prep", "lib/GLYCAM_amino_06j_12SB.lib",
        "lib/GLYCAM_aminoct_06j_12SB.lib", "lib/GLYCAM_aminont_06j_12SB.lib",
        "parm/frcmod.opc", "parm/frcmod.ionslm_126_opc",
    ]
    return {str(directory / name): digest_file(directory / name) for name in sources if (directory / name).is_file()}


def _source_map(topology, positions, ir, original_to_native, links, source_atoms):
    from .topology import _bond_indices

    xyz = np.asarray(positions.value_in_unit(unit.angstrom))
    final = ir.positions_angstrom
    by_residue_name = {(a.residue.index, a.name): a.index for a in ir.topology.atoms()}
    mapped = {}
    for atom in topology.atoms():
        native = original_to_native.get(atom.index)
        if native is None:
            continue
        target = by_residue_name.get(native)
        if target is None:
            raise ValueError(f"native glycan assembly could not retain coordinates of observed atom {atom}")
        mapped[atom.index] = target
    if not mapped or len(set(mapped.values())) != len(mapped):
        raise ValueError("native glycan assembly could not map the observed solute atoms uniquely")
    delta = np.asarray([final[target] - xyz[origin] for origin, target in mapped.items()])
    offset = np.median(delta, axis=0)
    if np.max(np.linalg.norm(delta - offset, axis=1)) > 0.005:
        raise ValueError("native glycan assembly changed the relative positions of observed solute atoms")

    retained = set(mapped.values())
    populated_residues = {a.residue.index for a in ir.topology.atoms() if a.index in retained}
    for atom in ir.topology.atoms():
        if atom.residue.index in populated_residues and atom.index not in retained and (
            atom.element not in (None, app.element.hydrogen) and atom.name not in {"OXT", "OT2"}
        ):
            raise ValueError(f"native glycan assembly would have to reconstruct an unobserved solute heavy atom {atom}")

    expected_bonds = _bond_indices(ir.topology)
    bonded_terms = {pair(term.atom1.idx, term.atom2.idx) for term in ir.structure.bonds if term.type and term.type.k > 0}
    parameterized = expected_bonds & bonded_terms
    for first, second in topology.bonds():
        if first.residue is second.residue or first.index not in mapped or second.index not in mapped:
            continue
        if pair(mapped[first.index], mapped[second.index]) not in parameterized:
            raise ValueError(f"native glycan assembly did not parameterize the source connection {first} to {second}")
    reported = []
    for link in links:
        first, second = link.donor.index, link.acceptor.index
        if first not in mapped or second not in mapped:
            raise ValueError("a source atom that defines a glycan link was removed by the parameterizer")
        indices = pair(mapped[first], mapped[second])
        if indices not in parameterized:
            raise ValueError(f"no native bonded potential for deposited {link.kind} link {link.donor} to {link.acceptor}")
        reported.append({
            "kind": link.kind, "donor": source_atoms[link.donor.id], "acceptor": source_atoms[link.acceptor.id],
            "atoms": [mapped[first], mapped[second]],
        })
    return mapped, reported, offset.tolist()


def _amber_atom_names(topology, ir, links):
    by_name = {(a.residue.index, a.name) for a in ir.topology.atoms()}
    leaving = {(link.donor.residue.index, "O1") for link in links}
    names = {}
    for atom in topology.atoms():
        if atom.element is None or atom.element == app.element.hydrogen:
            continue
        name = atom.name
        if atom.residue.name in {"NAG", "NDG", "NGA", "A2G"}:
            name = {"C7": "C2N", "O7": "O2N", "C8": "CME"}.get(name, name)
        key = atom.residue.index, name
        if key not in by_name and key in leaving:
            continue
        names[atom.index] = key
    return names


def assemble_glycosylated(
    source, topology, positions, source_atoms, links, *, family, model_number, cutoff, padding, salt,
    neutralize, positive, negative,
):
    from ._charmm_glycans import build_charmm_glycan

    waters = [residue for residue in topology.residues() if residue.name == "HOH"]
    if waters:
        solute = app.Modeller(topology, positions)
        solute.delete(waters)
        topology, positions = solute.topology, solute.positions
        links = glycan_links(topology)
    if positive not in _MONOVALENT_CATIONS or negative not in _MONOVALENT_ANIONS:
        raise ValueError("glycan solvation requires supported monovalent ion names")
    sulfated = any(residue.name in SULFATED_SUGARS for residue in topology.residues())
    modifications = validate_gag_geometry(topology, positions, links) if sulfated else []
    diagnostics = []
    with TemporaryDirectory(prefix="uniprotff-glycan-") as directory:
        work = Path(directory)
        prepared = None
        if family == "amber19sb" or not sulfated:
            amber, env = _amber_environment()
        if not sulfated:
            prepared = _prepare(topology, positions, links, work, amber, env)
            diagnostics.extend(prepared.diagnostics)
        if family == "amber19sb":
            gag = None
            if sulfated:
                from ._glycam_glycans import prepare_glycam_gag

                gag = prepare_glycam_gag(work, topology, positions, links, modifications, amber, env)
                residue_count = gag.residue_count
            else:
                residue_count = topology.getNumResidues()
                if set(prepared.names) != set(range(residue_count)):
                    raise ValueError("CPPTRAJ changed the number or order of glycosylated solute residues")
            ir, ir.native_amber, names, solute_charge = _amber_model(
                work, amber, env, residue_count, padding, salt, neutralize, positive, negative, cutoff,
            )
            native_source = {
                "builder": "AmberTools 26 CPPTRAJ and LEaP",
                "templates": names,
                "inputs_sha256": _amber_forcefield_sources(amber),
                "solute_charge_e": solute_charge,
            }
            if gag is None:
                atom_names = _amber_atom_names(topology, ir, links)
            else:
                atom_names = gag.original_to_native
                gag_residues = ir.native_amber.residues[gag.protein_residues:gag.residue_count]
                actual_charge = sum(atom.charge for residue in gag_residues for atom in residue.atoms)
                if abs(actual_charge - gag.expected_charge) > 2e-4:
                    raise ValueError(
                        f"GLYCAM GAG charge is {actual_charge:.6f} e, expected {gag.expected_charge:+d} e"
                    )
                native_source.update(gag.provenance)
                diagnostics.extend(native_source.pop("diagnostics"))
                native_source["gag_charge_e"] = actual_charge
                native_source["builder"] = "AmberTools 26 LEaP with GLYCAM06j-1 sulfate templates"
                if gag.protein_residues:
                    native_source["protein_preparer"] = "AmberTools 26 CPPTRAJ"
            # Context distinguishes CMAP grids for otherwise identical Amber atom types.
            from ._topology_openmm import parmed_structure
            contextual_types = list(ir.reference_types)
            for term in ir.structure.cmaps:
                for index in range(1, 6):
                    atom = getattr(term, f"atom{index}")
                    contextual_types[atom.idx] = f"{atom.type}:{atom.residue.idx}"
            ir.structure = parmed_structure(ir.topology, ir.system, ir.positions, contextual_types, set())
            ir.provenance.pop("forcefield_xml", None)
            transient_digests = ir.provenance.pop("inputs_sha256")
            ir.provenance["native_topology_sha256"] = next(
                digest for path, digest in transient_digests.items() if Path(path).suffix == ".prmtop"
            )
        else:
            ir, atom_names, native_source = build_charmm_glycan(
                work, topology, positions, links, prepared, padding, salt, neutralize, positive, negative, cutoff,
            )
        mapped, edges, offset = _source_map(topology, positions, ir, atom_names, links, source_atoms)
        if modifications:
            bonded = {pair(term.atom1.idx, term.atom2.idx) for term in ir.structure.bonds if term.type and term.type.k > 0}
            sulfate_sites = []
            for anchor, sulfur, modification in modifications:
                indices = pair(mapped[anchor.index], mapped[sulfur.index])
                if indices not in bonded:
                    raise ValueError(f"missing native sulfur bond potential at {anchor.residue} {modification.kind}")
                sulfate_sites.append({
                    "kind": modification.kind, "anchor": source_atoms[anchor.id], "sulfur": source_atoms[sulfur.id],
                    "atoms": indices, "patch": "SO3" if family == "amber19sb" else modification.patch,
                })
            native_source["modifications"] = sulfate_sites
    ir.source_atoms = {mapped[atom.index]: source_atoms[atom.id]
                       for atom in topology.atoms() if atom.index in mapped and atom.id in source_atoms}
    charge = ir.charge_e
    if abs(charge - round(charge)) > 2e-4 or padding is not None and neutralize and abs(charge) > 2e-4:
        raise ValueError(f"native glycan assembly has unexpected whole-system charge {charge:.6g} e")
    counts = Counter(r.name for r in ir.topology.residues() if all(a.index not in ir.source_atoms for a in r.atoms())
                     and len(list(r.atoms())) == 1)
    provenance = {
        "source": str(source.resolve()), "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "model": model_number, "glycosylation": {**native_source, "links": edges, "solute_translation_angstrom": offset},
        "geometry_reference": "observed_atom_coordinates",
        "solvation": {
            "padding_nm": padding, "ionic_strength_molar": salt, "neutralize": neutralize,
            "positive_ion": positive, "negative_ion": negative, "added_ions": dict(counts),
            "replaced_input_waters": len(waters),
        },
        "bonded_coordination": False, "expected_charge_e": 0 if padding is not None and neutralize else round(charge),
    }
    ir.provenance.update(provenance)
    ir.diagnostics.extend(diagnostics)
    return ir
