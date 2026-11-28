"""Mirror stock ff19SB peptide CMAPs for CCD-verified amino acid enantiomers."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from math import sin

import numpy as np
import openmm as mm
from openmm import unit


# The D/L CCD heavy-atom names, elements and covalent graphs agree for these pairs.
FF19SB_D_RESIDUE_ALIASES = {
    "DAL": "ALA", "DAR": "ARG", "DSG": "ASN", "DAS": "ASP", "DCY": "CYS",
    "DGN": "GLN", "DGL": "GLU", "DHI": "HIS", "DIL": "ILE", "DLE": "LEU",
    "DLY": "LYS", "MED": "MET", "DPN": "PHE", "DPR": "PRO", "DSN": "SER",
    "DTH": "THR", "DTR": "TRP", "DTY": "TYR", "DVA": "VAL",
}
_ADDITIONAL_STEREOCENTERS = {
    "DIL": ("CB", ("CA", "CG1", "CG2"), "R"),
    "DTH": ("CB", ("CA", "OG1", "CG2"), "S"),
}
_ENERGY = unit.kilojoule_per_mole


def _stereocenters(names, coordinates, component, label):
    alpha = ("CA", ("N", "C", "CB"), "S" if component == "DCY" else "R")
    extra = _ADDITIONAL_STEREOCENTERS.get(component)
    centers = []
    for center, neighbors, cip in (alpha,) if extra is None else (alpha, extra):
        if not {center, *neighbors} <= names.keys():
            raise ValueError(f"{label} lacks the named heavy atoms for its {center} stereocenter")
        vectors = [coordinates[names[name]] - coordinates[names[center]] for name in neighbors]
        volume = float(np.linalg.det(vectors))
        if not volume < -1.0:
            raise ValueError(f"{label} atoms do not realize the CCD {center} {cip} stereochemistry")
        centers.append({
            "center": center, "ordered_heavy_neighbors": list(neighbors),
            "atom_indices": [names[name] for name in (center, *neighbors)],
            "ccd_cip": cip, "signed_volume_angstrom3": volume,
        })
    return centers


def _peptide_attachments(residue, names, atoms, adjacent, label):
    ends = []
    for center, partner, element in (("N", "C", "C"), ("C", "N", "N")):
        external = [
            index for index in adjacent[names[center]]
            if atoms[index].residue != residue and atoms[index].name == partner
            and atoms[index].element is not None and atoms[index].element.symbol == element
        ]
        if len(external) > 1:
            raise ValueError(f"{label} has an ambiguous peptide attachment at {center}")
        ends.append(external[0] if external else None)
    return tuple(ends)


def _collect_sites(topology, positions, source_atoms, templates):
    coords = np.asarray(positions.value_in_unit(unit.angstrom))
    atoms = list(topology.atoms())
    adjacent = defaultdict(set)
    for first, second in topology.bonds():
        adjacent[first.index].add(second.index)
        adjacent[second.index].add(first.index)
    sites = {}
    owners = {}
    for residue in topology.residues():
        members = list(residue.atoms())
        references = {
            atom.name: source_atoms[atom.index]
            for atom in members
            if atom.index in source_atoms and source_atoms[atom.index]["resname"] in FF19SB_D_RESIDUE_ALIASES
        }
        if not references:
            continue
        origin = references.get("CA") or next(iter(references.values()))
        code = origin["resname"]
        label = f"{origin['chain']}:{origin['residue']} {code}"
        if residue.name == code:
            raise ValueError(f"{label} has already been assigned its D residue template")
        names = {atom.name: atom.index for atom in members}
        centers = _stereocenters(names, coords, code, label)
        before, after = _peptide_attachments(residue, names, atoms, adjacent, label)
        if before is None:
            position = "isolated" if after is None else "n_terminal"
        else:
            position = "c_terminal" if after is None else "internal"
        center = names["CA"]
        sites[center] = {
            "site": origin, "residue": residue, "label": label, "names": names,
            "expected_path": (before, names["N"], center, names["C"], after),
            "peptide_position": position,
            "parent_residue": FF19SB_D_RESIDUE_ALIASES[code],
            "parent_template": templates[residue.index],
            "chiral_volume_angstrom3": centers[0]["signed_volume_angstrom3"],
            "stereocenters": centers,
            "independent_torsions": Counter(),
            "cmap_terms": [],
        }
        owners.update((atom.index, center) for atom in members)
    return sites, owners, adjacent


def _check_independent_torsions(system, sites, owners, adjacent):
    for force in system.getForces():
        if not isinstance(force, (mm.PeriodicTorsionForce, mm.CustomTorsionForce, mm.RBTorsionForce)):
            continue
        for index in range(force.getNumTorsions()):
            term = force.getTorsionParameters(index)
            indices = term[:4]
            centers = {owners[atom] for atom in indices if atom in owners}
            if not centers:
                continue
            if isinstance(force, mm.CustomTorsionForce):
                raise ValueError("a custom torsion touches a reflected ff19SB D residue without a parity proof")
            if isinstance(force, mm.PeriodicTorsionForce):
                phase, height = term[5].value_in_unit(unit.radian), term[6].value_in_unit(_ENERGY)
                # LEaP can serialize a native 180-degree term as 3.141594 rad.
                sine = abs(sin(phase))
                if sine > 2e-6 and abs(height) * sine > 1e-8:
                    raise ValueError(f"ff19SB torsion {list(indices)} is not invariant under geometric reflection")
            # RB terms use powers of cos(theta-pi), also invariant under reflection.
            kind = "proper" if all(b in adjacent[a] for a, b in zip(indices, indices[1:])) else "improper"
            for center in centers:
                sites[center]["independent_torsions"][kind] += 1


def _reflect_cmaps(system, sites):
    for force in system.getForces():
        if not isinstance(force, mm.CMAPTorsionForce):
            continue
        reflected_maps = {}
        for index in range(force.getNumTorsions()):
            parent, *indices = force.getTorsionParameters(index)
            first, second = tuple(indices[:4]), tuple(indices[4:])
            center = first[2]
            if center not in sites:
                continue
            site = sites[center]
            path = (*first, second[-1])
            expected = site["expected_path"]
            if first[1:] != second[:3] or path not in (expected, expected[::-1]):
                raise ValueError(f"{site['label']} CMAP does not use its ordered peptide backbone")
            if parent not in reflected_maps:
                size, values = force.getMapParameters(parent)
                original = np.asarray(values.value_in_unit(_ENERGY), dtype=float).reshape(size, size)
                if size != 24 or not np.isfinite(original).all():
                    raise ValueError(f"{site['label']} parent ff19SB CMAP is not a finite 24-point map")
                opposite = -np.arange(size) % size
                reflected = original[np.ix_(opposite, opposite)].ravel()
                reflected_maps[parent] = {
                    "map": force.addMap(size, reflected.tolist() * _ENERGY),
                    "grid_size": size,
                    "grid_sha256": sha256(reflected.astype("<f8").tobytes()).hexdigest(),
                    "parent_grid_sha256": sha256(original.astype("<f8").tobytes()).hexdigest(),
                }
            record = reflected_maps[parent]
            force.setTorsionParameters(index, record["map"], *indices)
            site["cmap_terms"].append({
                **{key: value for key, value in record.items() if key != "map"},
                "torsions_zero_based": [list(first), list(second)],
            })


def reflect_ff19sb_d_residues(topology, system, positions, source_atoms, reference_types, templates) -> list[dict]:
    """Transfer parent ff19SB typing and reflect only the D-centered backbone maps."""
    sites, owners, adjacent = _collect_sites(topology, positions, source_atoms, templates)
    if not sites:
        return []
    _check_independent_torsions(system, sites, owners, adjacent)
    _reflect_cmaps(system, sites)
    reports = []
    for site in sites.values():
        terms = site["cmap_terms"]
        if bool(terms) != (site["peptide_position"] == "internal"):
            raise ValueError(f"{site['label']} native CMAP coverage disagrees with its peptide attachments")
        residue = site.pop("residue")
        names = site.pop("names")
        site.pop("label")
        site.pop("expected_path")
        code = site["site"]["resname"]
        residue.name = code
        if terms:
            templates[residue.index] += f" with reflected {code} CMAP"
            for name in ("N", "CA", "C"):
                reference_types[names[name]] += f":{code}-CMAP"
        else:
            templates[residue.index] += f" with {code} stereochemistry"
        first = terms[0] if terms else {}
        site.update(
            cmap_grid_size=first.get("grid_size"),
            cmap_grid_sha256=first.get("grid_sha256"),
            cmap_torsions_zero_based=first.get("torsions_zero_based"),
            transform="E_D(phi,psi)=E_L(-phi,-psi)" if terms else None,
            ccd_url=f"https://www.rcsb.org/ligand/{code}",
            independent_torsions={
                "proper": site["independent_torsions"]["proper"],
                "improper": site["independent_torsions"]["improper"],
                "parity": "even under angle reflection",
            },
        )
        reports.append(site)
    return reports


def reflect_ff19sb_d_alanine(topology, system, positions, source_atoms, reference_types, templates) -> list[dict]:
    """Compatibility entry point for callers that requested only D-alanine."""
    alanine = {index: record for index, record in source_atoms.items() if record["resname"] == "DAL"}
    return reflect_ff19sb_d_residues(topology, system, positions, alanine, reference_types, templates)
