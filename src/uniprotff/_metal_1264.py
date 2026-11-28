"""Native Amber OPC Li–Merz 12–6–4 assembly and potential retention."""

from __future__ import annotations

from pathlib import Path

import gemmi
import numpy as np
from openmm import CustomNonbondedForce, app, unit
from parmed.amber import AmberOFFLibrary
from parmed.tools.exceptions import LJ12_6_4Error
from parmed.tools.actions import add12_6_4
from parmed.tools.add1264 import DEFAULT_C4_PARAMS

from ._metal_topology import is_metal
from .storage import digest_file

MODE = "12-6-4"
LJ_FILE = "parm/frcmod.ionslm_1264_opc"
_POLARIZABILITY = "parm/lj_1264_pol.dat"
_ION_LIBRARY = "lib/atomic_ions.lib"


def select_centers(topology, source_atoms, *, model, overrides, covalent) -> list:
    centers = []
    requested = {index for index, mode in overrides.items() if mode == MODE}
    found = set()
    for atom in topology.atoms():
        if not is_metal(atom):
            continue
        index = source_atoms[atom.id]["model_atom_index"]
        if overrides.get(index, model) != MODE:
            continue
        if len(list(atom.residue.atoms())) != 1 or any(atom.index in edge for edge in covalent):
            raise ValueError(f"metal {index}: 12-6-4 needs an independent noncovalent monatomic ion")
        found.add(index)
        centers.append(atom)
    if not centers or requested - found:
        raise ValueError("12-6-4 requires selected monatomic metal sites in the input")
    return centers


def _ion_records(centers, data):
    templates = AmberOFFLibrary.parse(str(data / _ION_LIBRARY))
    records = []
    for atom in centers:
        label = atom.residue.name
        reference = templates.get(label, templates.get(label.upper()))
        if reference is None or len(reference.atoms) != 1:
            raise ValueError(f"OPC 12-6-4 has no supported atomic ion template for {label}")
        native, = reference.atoms
        charge = round(native.charge)
        if (native.atomic_number != atom.element.atomic_number or abs(native.charge - charge) > 1e-10
                or f"{atom.element.symbol}{charge}" not in DEFAULT_C4_PARAMS["OPC"]):
            raise ValueError(f"OPC 12-6-4 has no parameters for the native {label} metal and charge")
        records.append({"resname": label, "element": atom.element.symbol, "formal_charge_e": charge,
                        "native_atom_name": native.name, "native_atom_type": native.type,
                        "water_oxygen_c4_kcal_mol_angstrom4": DEFAULT_C4_PARAMS["OPC"][f"{atom.element.symbol}{charge}"]})
    return records


def add_native_1264(ir, centers, amber: Path, work: Path, cutoff: float, *, source, source_atoms):
    """Write native coefficients via ParmEd and import the exact OpenMM potential."""
    from .components import ComponentLibrary

    data = amber / "dat" / "leap"
    records = _ion_records(centers, data)
    library = ComponentLibrary(source)
    deposited = gemmi.read_structure(str(source))
    for atom, row in zip(centers, records, strict=True):
        identity = source_atoms[atom.id]
        native = ir.native_amber.residues[atom.residue.index].atoms
        if len(native) != 1 or native[0].type != row["native_atom_type"] or abs(native[0].charge - row["formal_charge_e"]) > 1e-6:
            raise ValueError(f"{atom.residue.name} did not receive the expected native OPC 12-6-4 ion type")
        source_model = deposited[identity["model"] - 1]
        reported = [item.charge for chain in source_model if chain.name == identity["chain"]
                    for residue in chain if str(residue.seqid) == identity["residue"]
                    and residue.name == identity["resname"] for item in residue if item.name == identity["atom"]
                    and item.charge]
        comp = library.lookup(row["resname"])
        ccd_charge = next(iter(comp.atoms.values())).formal_charge if comp and len(comp.atoms) == 1 else None
        if (reported and set(reported) != {row["formal_charge_e"]}) or (
            not reported and ccd_charge not in (None, 0, row["formal_charge_e"])
        ):
            raise ValueError(f"oxidation-state evidence for {atom.residue.name} disagrees with the 12-6-4 native template")
        if not reported and not ccd_charge and row["element"] not in {"Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba", "Zn"}:
            raise ValueError(f"{atom.residue.name} requires a deposited or CCD ionic charge to select 12-6-4")
        row["charge_evidence"] = "deposited formal charge" if reported else "CCD ionic charge" if ccd_charge else "native monatomic template"
        row["native_atom_index"] = native[0].idx
        row["source"] = identity

    selected = {row["native_atom_index"] for row in records}
    by_type = set(ir.native_amber.parm_data["ATOM_TYPE_INDEX"][index] for index in selected)
    associated = {index for index, kind in enumerate(ir.native_amber.parm_data["ATOM_TYPE_INDEX"]) if kind in by_type}
    if associated != selected:
        raise ValueError("a selected 12-6-4 ion shares its native LJ type with another ion; explicitly select both")
    mask = "@" + ",".join(str(index + 1) for index in sorted(selected))
    polarizability = data / _POLARIZABILITY
    try:
        add12_6_4(ir.native_amber, mask, "watermodel", "OPC", "polfile", str(polarizability)).execute()
    except (KeyError, LJ12_6_4Error) as exc:
        raise ValueError(f"OPC 12-6-4 requires known polarizabilities for every native atom type: {exc}") from exc
    coefficients = ir.native_amber.parm_data["LENNARD_JONES_CCOEF"]
    if not any(coefficients) or not np.isfinite(coefficients).all():
        raise ValueError("AmberTools/ParmEd did not produce valid 12-6-4 pair coefficients")
    path = work / "model-1264.prmtop"
    ir.native_amber.write_parm(str(path))
    native = app.AmberPrmtopFile(str(path))
    box = ir.topology.getPeriodicBoxVectors()
    if box is not None:
        native.topology.setPeriodicBoxVectors(box)
    exact = native.createSystem(
        nonbondedMethod=app.PME if box is not None else app.NoCutoff,
        nonbondedCutoff=cutoff * unit.nanometer, rigidWater=True, flexibleConstraints=True,
    )
    c4_forces = [
        force for force in exact.getForces() if isinstance(force, CustomNonbondedForce)
        and "ccoef" in force.getEnergyFunction()
    ]
    if len(c4_forces) != 1 or exact.getNumParticles() != ir.system.getNumParticles():
        raise ValueError("OpenMM did not load the native Amber 12-6-4 interaction")
    c4_forces[0].setName("Amber1264")
    ir.system = exact
    return {
        "model": MODE, "water_model": "OPC", "sites": records,
        "amber_inputs_sha256": {name: digest_file(data / name) for name in (_ION_LIBRARY, LJ_FILE, _POLARIZABILITY)},
        "native_topology_sha256": digest_file(path), "nonzero_c4_coefficients": int(np.count_nonzero(coefficients)),
        "cutoff_nm": cutoff if box is not None else None, "formats": ["amber", "openmm"],
    }
