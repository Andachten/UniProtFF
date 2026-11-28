"""Build validated noncanonical peptide residues from native CHARMM36m parameters."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import warnings

import gemmi
import numpy as np
import openmm as mm
from openmm import app, unit
import parmed

from ._charmm_glycans import (
    _HISTIDINES, _ION_NAMES, _PackingNonbonded, _native_psf_system, _patches, _read_psf,
    _solute_coordinates, _solvent_records,
)
from ._glycosylation import _source_map
from ._native_charmm_residues import (
    D_AMINO_STREAM, MODIFIED_STREAM, NATIVE_RESIDUES, native_charmm_residue_catalog, resolve_native_residue,
)
from .storage import digest_file


_ROOT = Path(__file__).resolve().parents[2]
_RTF_ENTRIES = re.compile(r"(?im)^[ \t]*(?:RESI|PRES)[ \t]+(\S+)")
_RTF_MASSES = re.compile(r"(?im)^[ \t]*MASS[ \t]+\S+[ \t]+(\S+)[^\n]*")
_MIRROR_TYPES = {"CTD1": "CT1", "CPD1": "CP1"}


@dataclass(frozen=True)
class _Site:
    residue: app.topology.Residue
    template: str
    charge_e: int
    chemical_state: str
    stereocenters: list[dict]


def has_native_charmm_residues(topology: app.Topology) -> bool:
    return any(residue.name in NATIVE_RESIDUES for residue in topology.residues())


def _native_files(sites, work):
    top = Path(os.environ.get("UNIPROTFF_CHARMM_TOPPAR", _ROOT / "downloads/forcefields/charmm-feb26/toppar"))
    top = top.resolve()
    selected = {}
    for site in sites:
        stream = NATIVE_RESIDUES[site.residue.name].topology_source
        selected.setdefault(stream, set()).add(site.template)
    base = [top / "top_all36_prot.rtf", top / "par_all36m_prot.prm", top / "toppar_water_ions.str"]
    if MODIFIED_STREAM in selected:
        base += [top / "top_all36_cgenff.rtf", top / "par_all36_cgenff.prm"]
    streams = [top / "stream/prot" / name for name in sorted(selected, reverse=True)]
    native = base + streams
    if missing := [str(path) for path in native if not path.is_file()]:
        raise ValueError(f"the official CHARMM36m preparation sources are missing: {missing}")
    rtfs = []
    declared_types = set()
    for path in (p for p in native if p.suffix in {".rtf", ".str"} and p.name != "top_all36_cgenff.rtf"):
        text = path.read_text(encoding="latin-1")
        if path.suffix == ".str":
            match = re.search(r"(?ims)^\s*read rtf[^\n]*\n(.*?)^END\s*$", text)
            if match is None:
                raise ValueError(f"missing official CHARMM RTF section in {path}")
            text = match[1]
            if wanted := selected.get(path.name):
                entries = list(_RTF_ENTRIES.finditer(text))
                fragments = {
                    entry[1].upper(): text[entry.start():entries[index + 1].start() if index + 1 < len(entries) else len(text)]
                    for index, entry in enumerate(entries) if entry[1].upper() in wanted
                }
                if missing := wanted - fragments.keys():
                    raise ValueError(f"{path}: missing official CHARMM residue definitions {sorted(missing)}")
                text = text[:entries[0].start()] + "".join(fragments.values())
            text += "\nEND\n"
        text = re.sub(r"(?im)^(auto\w*\s+angles\s+dihe\w*)\s+patch\b", r"\1", text)
        output = work / f"{path.stem}.rtf"
        output.write_text(text, encoding="latin-1")
        rtfs.append(output)
        declared_types.update(match[1].upper() for match in _RTF_MASSES.finditer(text))
    if MODIFIED_STREAM in selected:
        source = (top / "top_all36_cgenff.rtf").read_text(encoding="latin-1")
        masses = [match[0] for match in _RTF_MASSES.finditer(source) if match[1].upper() not in declared_types]
        output = work / "cgenff-atom-types.rtf"
        output.write_text("* Native CHARMM CGenFF atom masses\n*\n36 1\n" + "\n".join(masses) + "\nEND\n",
                          encoding="latin-1")
        rtfs.insert(2, output)
    return native, rtfs


def _peptide_segments(topology, xyz, sites):
    """Segment validated peptide edges and reject crosslinks requiring a distinct native patch."""
    site_templates = {site.residue.index: site.template for site in sites}
    by_residue = {r.index: {a.name: a for a in r.atoms()} for r in topology.residues()}
    observed = {frozenset((a.index, b.index)) for a, b in topology.bonds() if a.residue is not b.residue}
    peptide = set()
    inferred = []
    proteins = []
    for chain in topology.chains():
        residues = list(chain.residues())
        if not residues:
            continue
        proteins.append([residues[0]])
        for left, right in zip(residues, residues[1:]):
            carbon, nitrogen = by_residue[left.index].get("C"), by_residue[right.index].get("N")
            adjacent = False
            if carbon is not None and nitrogen is not None:
                pair = frozenset((carbon.index, nitrogen.index))
                adjacent = pair in observed
                if not adjacent and (left.index in site_templates or right.index in site_templates):
                    distance = float(np.linalg.norm(xyz[carbon.index] - xyz[nitrogen.index]))
                    adjacent = "OXT" not in by_residue[left.index] and 0.95 <= distance <= 1.95
                if adjacent and pair not in observed:
                    topology.addBond(carbon, nitrogen)
                    inferred.append({"atoms": sorted(pair), "distance_angstrom": distance})
                if adjacent:
                    peptide.add(pair)
            if not adjacent:
                proteins.append([])
            proteins[-1].append(right)

    explicit = []
    for first, second in topology.bonds():
        if first.residue is second.residue:
            continue
        pair = frozenset((first.index, second.index))
        if pair not in peptide and not (
            first.name == second.name == "SG" and first.residue.name == second.residue.name == "CYS"
        ):
            raise ValueError(f"the native linear peptide model requires a matched patch for explicit link {first}–{second}")
        explicit.append(tuple(sorted(pair)))

    segments, address, names = [], {}, {}
    for index, protein in enumerate(proteins, 1):
        segment = f"P{index:03d}"
        if protein[0].index in site_templates or protein[-1].index in site_templates:
            bad = protein[0] if protein[0].index in site_templates else protein[-1]
            raise ValueError(f"{bad}: the curated native CHARMM mapping requires an internal peptide residue with both backbone links")
        entries = []
        for residue in protein:
            if residue.index not in site_templates and not (
                gemmi.find_tabulated_residue(residue.name).is_amino_acid() or residue.name in _HISTIDINES
            ):
                raise ValueError(f"no native CHARMM peptide template for {residue}")
            name = site_templates.get(residue.index, _HISTIDINES.get(residue.name, residue.name))
            number = str(residue.index + 1)
            names[residue.index] = name
            address[residue.index] = segment, number
            entries.append((number, name, segment))
        first_patch = {"GLY": "GLYP", "PRO": "PROP"}.get(entries[0][1], "NTER")
        segments.append((segment, entries, first_patch, "CTER", True))
    return segments, address, names, explicit, inferred


def _check_geometry(residue, xyz, definition):
    by_name = {atom.name: atom.index for atom in residue.atoms()}
    checks = []
    for center in definition.stereocenters:
        needed = {center.atom, *center.neighbors}
        if not needed <= by_name.keys():
            raise ValueError(f"{residue}: deposited stereochemistry lacks {sorted(needed - by_name.keys())}")
        origin = xyz[by_name[center.atom]]
        volume = float(np.linalg.det([xyz[by_name[atom]] - origin for atom in center.neighbors]))
        if not np.isfinite(volume) or abs(volume) < 0.8:
            raise ValueError(f"{residue}.{center.atom}: observed stereochemistry is unresolved (signed volume {volume:g} Å³)")
        if center.sign * volume < 0:
            raise ValueError(f"{residue}.{center.atom}: observed geometry contradicts the CCD stereochemistry")
        checks.append({"atom": center.atom, "ordered_neighbors": list(center.neighbors), "ccd_cip": center.cip,
                       "signed_volume_angstrom3": volume, "expected_sign": center.sign})
    return checks


def _coordinates(topology, positions, segments, address, names, parameters):
    coords, names_by_atom = _solute_coordinates(topology, positions, segments, address, names, ())
    xyz = np.asarray(positions.value_in_unit(unit.angstrom))
    termini = {family[1][0][0] for family in segments}
    aliases = {r.index: dict(NATIVE_RESIDUES[r.name].aliases)
               for r in topology.residues() if r.name in NATIVE_RESIDUES}
    address_aliases = {address[i]: values for i, values in aliases.items()}
    coords = [(s, r, address_aliases.get((s, r), {}).get(n, n), xyz) for s, r, n, xyz in coords]
    names_by_atom = {i: (s, r, address_aliases.get((s, r), {}).get(n, n))
                     for i, (s, r, n) in names_by_atom.items()}
    for atom in topology.atoms():
        if atom.element is None:
            raise ValueError(f"the CHARMM protein input contains a nonchemical particle: {atom}")
        if atom.element != app.element.hydrogen:
            continue
        segment, rid = address[atom.residue.index]
        name = atom.name
        if rid in termini and name in {"H1", "H2", "H3"}:
            name = "HT" + name[-1]
        elif name == "H":
            name = "HN"
        name = aliases.get(atom.residue.index, {}).get(name, name)
        native = parameters.residues[names[atom.residue.index]]
        if name not in {item.name for item in native.atoms} | {"HT1", "HT2", "HT3", "HN"}:
            raise ValueError(f"unmapped deposited CHARMM hydrogen {atom}; provide native atom names")
        coords.append((segment, rid, name, xyz[atom.index].tolist()))
        names_by_atom[atom.index] = (segment, rid, name)
    if len(set(names_by_atom.values())) != len(names_by_atom):
        raise ValueError("two deposited atoms map to one CHARMM residue atom")

    for residue in topology.residues():
        if residue.name not in NATIVE_RESIDUES:
            continue
        observed = {names_by_atom[a.index][2]: a.element.atomic_number for a in residue.atoms()
                    if a.element != app.element.hydrogen}
        expected = {
            a.name: parameters.atom_types_str[a.type].atomic_number
            for a in parameters.residues[names[residue.index]].atoms
            if parameters.atom_types_str[a.type].atomic_number > 1
        }
        if observed != expected:
            missing, extra = sorted(expected.keys() - observed.keys()), sorted(observed.keys() - expected.keys())
            unequal = sorted(key for key in expected.keys() & observed.keys() if observed[key] != expected[key])
            raise ValueError(f"{residue}: native CHARMM heavy atom mismatch (missing {missing}, extra {extra}, element {unequal})")
    return coords, names_by_atom


def _audit_site_parameters(psf, parameters, native_residue_indices, address, special):
    reports = []
    for site in special:
        residue = site.residue
        definition = NATIVE_RESIDUES[residue.name]
        segment, number = address[residue.index]
        native = psf.residues[native_residue_indices[(segment, number)]]
        types = {atom.name: atom.type for atom in native.atoms}
        expected = parameters.residues[site.template]
        alpha = next(atom for atom in native.atoms if atom.name == "CA")
        native_cmaps = [cmap for cmap in psf.cmaps if cmap.atom3.idx == alpha.idx]
        if len(native_cmaps) != definition.cmap_count:
            raise ValueError(f"{residue}: expected {definition.cmap_count} internal native CMAP, found {len(native_cmaps)}")
        if set(types) != {atom.name for atom in expected.atoms}:
            raise ValueError(f"{residue}: this native mapping requires an internal peptide residue")
        charges = {atom.name: atom.charge for atom in native.atoms}
        if any(types[atom.name] != atom.type or abs(charges[atom.name] - atom.charge) > 2e-7 for atom in expected.atoms):
            raise ValueError(f"{residue}: assembled site differs from its declared CHARMM template")
        if abs(sum(charges.values()) - site.charge_e) > 2e-6:
            raise ValueError(f"{residue}: the native template charge differs from the curated chemical state")
        cmap_key, size, label = None, None, "native RTF specifies zero backbone CMAP terms"
        if native_cmaps:
            cmap = native_cmaps[0]
            first, second, central, fourth, last = (getattr(cmap, f"atom{n}").type for n in range(1, 6))
            cmap_key = (first, second, central, fourth, second, central, fourth, last)
            if parameters.cmap_types.get(cmap_key) != cmap.type:
                raise ValueError(f"{residue}: assembled CMAP disagrees with the published atom-type table {cmap_key}")
            size, label = cmap.type.resolution, "native CHARMM backbone CMAP"
            if definition.topology_source == D_AMINO_STREAM:
                key_l = tuple(_MIRROR_TYPES.get(item, item) for item in cmap_key)
                l_map, d_map = parameters.cmap_types[key_l], cmap.type
                opposite = -np.arange(size) % size
                l_grid, d_grid = (np.asarray(list(grid.grid)).reshape(size, size) for grid in (l_map, d_map))
                mirrored = l_grid[np.ix_(opposite, opposite)]
                if not np.allclose(mirrored, d_grid, rtol=0, atol=1e-9):
                    raise ValueError(f"{residue}: internal CMAP differs from the official mirrored D-residue grid")
                label = "official D-residue CMAP, E_D(phi,psi)=E_L(-phi,-psi)"
        reports.append({
            "chain": residue.chain.id, "residue": residue.id, "code": residue.name,
            "native_template": site.template, "chemical_state": site.chemical_state,
            "backbone_cmap": label, "cmap_atom_types": cmap_key, "cmap_grid_size": size,
            "alpha_carbon_type": types["CA"], "total_residue_charge_e": sum(charges.values()),
            "signed_alpha_volume_angstrom3": next((row["signed_volume_angstrom3"] for row in site.stereocenters
                                                  if row["atom"] == "CA"), None),
            "stereocenters": site.stereocenters, "atom_aliases": dict(definition.aliases),
            "ccd_url": f"https://files.rcsb.org/ligands/download/{residue.name}.cif",
        })
    return reports


def _restore_ordinary_self_lj14(psf, system):
    """Restore native same-type 1–4 radii if ParmEd converted the temporary NBFIX twice."""
    explicit = {frozenset((pair.atom1.idx, pair.atom2.idx)) for pair in psf.adjusts}
    corrections = []
    for force in system.getForces():
        if not isinstance(force, mm.NonbondedForce):
            continue
        for index in range(force.getNumExceptions()):
            first, second, charge, sigma, epsilon = force.getExceptionParameters(index)
            if epsilon.value_in_unit(unit.kilocalorie_per_mole) == 0 or frozenset((first, second)) in explicit:
                continue
            first_atom, second_atom = psf.atoms[first], psf.atoms[second]
            if (first_atom.atom_type is not second_atom.atom_type
                    or str(second_atom.atom_type) in first_atom.atom_type.nbfix):
                continue
            angstrom = sigma.value_in_unit(unit.angstrom)
            expected = first_atom.sigma_14
            if expected > 0 and np.isclose(angstrom, 0.1 * expected, rtol=1e-8, atol=1e-12):
                force.setExceptionParameters(index, first, second, charge, expected * unit.angstrom, epsilon)
                corrections.append({"atoms": sorted((first, second)), "type": first_atom.type,
                                    "sigma_before_angstrom": angstrom, "sigma_native_angstrom": expected})
    return corrections


def assemble_charmm_special(
    source, topology, positions, source_records, *,
    model_number, cutoff, padding, salt, neutralize, positive, negative,
):
    """Build curated internal residues with the native CHARMM RTF/PRM and modified TIP3P."""
    from ._native_protein import _with_author_ids
    from .topology import TopologyIR

    source = Path(source)
    xyz = np.asarray(positions.value_in_unit(unit.angstrom))
    special = []
    for residue in topology.residues():
        if residue.name in NATIVE_RESIDUES:
            definition, template, charge, evidence = resolve_native_residue(residue.name, (a.name for a in residue.atoms()))
            special.append(_Site(residue, template, charge, evidence, _check_geometry(residue, xyz, definition)))
    if not special:
        raise ValueError("this native CHARMM preparation requires a curated noncanonical peptide residue")
    segments, address, names, external, inferred = _peptide_segments(topology, xyz, special)
    patches = _patches(topology, (), address, names)
    psfgen = Path(os.environ.get("UNIPROTFF_PSFGEN_PYTHON", _ROOT / ".local/psfgen-1.0.5/bin/python")).resolve()
    if not psfgen.is_file():
        raise ValueError(f"project-local PSFGen is missing at {psfgen}")
    temporary_root = _ROOT / ".cache"
    temporary_root.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=temporary_root, prefix="charmm-protein-") as location:
        work = Path(location)
        native, rtfs = _native_files(special, work)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message='.*Ignoring "DELETE ACCE NE2".*', category=parmed.exceptions.ParameterWarning)
            warnings.filterwarnings("ignore", message="LONEPAIR type COLINEAR not supported.*",
                                    category=parmed.exceptions.ParameterWarning)
            parameters = parmed.charmm.CharmmParameterSet(*map(str, native))
        coords, atom_names = _coordinates(topology, positions, segments, address, names, parameters)
        (work / "empty.pdb").write_text("END\n", encoding="ascii")
        plan = {"topologies": list(map(str, rtfs)), "segments": segments, "patches": patches, "coordinates": coords}
        psf = _read_psf(work, psfgen, plan, parameters)
        if padding is not None:
            if positive not in _ION_NAMES or negative not in _ION_NAMES:
                raise ValueError("the native CHARMM water release does not supply the requested ion")
            solution = app.Modeller(psf.topology, psf.positions)
            solution.addSolvent(_PackingNonbonded(psf, parameters), model="tip3p", padding=padding * unit.nanometer,
                                ionicStrength=salt * unit.molar, neutralize=neutralize,
                                positiveIon=positive, negativeIon=negative)
            water_segments, water_positions = _solvent_records(solution, len(psf.residues), positive, negative)
            plan["segments"] += water_segments
            plan["coordinates"] += water_positions
            psf = _read_psf(work, psfgen, plan, parameters)
            psf.box_vectors = solution.topology.getPeriodicBoxVectors()
    native_indices = {(residue.segid, str(residue.number)): residue.idx for residue in psf.residues}
    site_reports = _audit_site_parameters(psf, parameters, native_indices, address, special)
    system = _native_psf_system(psf, cutoff)
    lj14_restored = _restore_ordinary_self_lj14(psf, system)
    assembled = TopologyIR(psf.topology, system, psf.positions, psf, "charmm36m",
                           [a.type for a in psf.atoms], [r.name for r in psf.residues], {}, {}, [], {}, [])
    expected = {original: (native_indices[(segment, res)], name) for original, (segment, res, name) in atom_names.items()}
    mapped, _, offset = _source_map(topology, positions, assembled, expected, (), source_records)
    if len(mapped) != topology.getNumAtoms():
        raise ValueError("the CHARMM preparation failed to map every deposited atom")
    native_bonds = {frozenset((bond.atom1.idx, bond.atom2.idx)) for bond in psf.bonds}
    if missing := [(first, second) for first, second in external
                   if frozenset((mapped[first], mapped[second])) not in native_bonds]:
        raise ValueError(f"the native CHARMM topology lost specified inter-residue bonds {missing}")
    prepared_xyz = assembled.positions_angstrom.copy()
    translation = np.asarray(offset) if np.linalg.norm(offset) > 0.002 else np.zeros(3)
    for original, dest in mapped.items():
        prepared_xyz[dest] = xyz[original] + translation
    psf.coordinates = prepared_xyz
    native_topology = _with_author_ids(assembled, topology, mapped)
    provenance = {
        "water_model": "CHARMM-modified TIP3P", "source": str(source.resolve()), "source_sha256": digest_file(source),
        "model": model_number, "expected_charge_e": round(assembled.charge_e), "explicit_gromacs_14": True,
        "geometry_reference": "observed_atom_coordinates",
        "native_protein": {"builder": "PSFGen and ParmEd", "site_templates": site_reports,
                           "files_sha256": {str(path): digest_file(path) for path in native},
                           "retained_inter_residue_bond_count": len(external),
                           "restored_native_lj14_radii": lj14_restored,
                           "inferred_peptide_edges": inferred, "solute_translation_angstrom": translation.tolist()},
    }
    sources = {mapped[atom.index]: source_records[atom.id] for atom in topology.atoms() if atom.id in source_records}
    return replace(assembled, topology=native_topology, positions=psf.positions, source_atoms=sources, provenance=provenance)
