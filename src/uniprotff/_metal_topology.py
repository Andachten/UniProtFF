"""Resolve metal connectivity before native force-field typing and exclusions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from math import isclose, isfinite

import gemmi

from ._topology_openmm import canonical, exception_parameters, pair, particle_parameters


_MODES = {"auto", "nonbonded", "bonded"}


def is_metal(atom):
    return atom.element is not None and gemmi.Element(atom.element.atomic_number).is_metal


@dataclass(frozen=True)
class MetalPlan:
    requested_model: str
    sites: list[dict]
    bonds: set[tuple[int, int]]
    angles: set[tuple[int, int, int]]

    def patch_targets(self, indices):
        return {
            "metal_bonds": {pair(indices[first], indices[second]) for first, second in self.bonds},
            "metal_angles": {canonical(tuple(indices[atom] for atom in angle)) for angle in self.angles},
        }

    def verify_and_report(self, system, indices, template_names, topology):
        """Verify native 1–2 and 1–3 exclusions and report final atom indices."""
        if self.bonds:
            exceptions = exception_parameters(system)
            excluded = self.bonds | {pair(first, last) for first, _, last in self.angles}
            for first, second in excluded:
                atoms = pair(indices[first], indices[second])
                values = exceptions.get(atoms)
                if values is None or abs(values[0]) > 1e-9 or abs(values[2]) > 1e-9:
                    raise ValueError(f"bonded metal pair {atoms} lacks its native nonbonded exclusion")

        if not self.sites:
            return []
        particles = particle_parameters(system)
        atom_residues = [atom.residue.index for atom in topology.atoms()]
        report = []
        for site in self.sites:
            center = indices[site["atom_index"]]
            charge, sigma, epsilon = particles[center]
            report.append({
                **site,
                "atom_index": center,
                "donors": [indices[atom] for atom in site["donors"]],
                "contacts": [indices[atom] for atom in site["contacts"]],
                "template": template_names[atom_residues[center]],
                "charge_e": charge,
                "sigma_nm": sigma,
                "epsilon_kj_mol": epsilon,
            })
        return report


def _provenance(site):
    source = site.get("provenance")
    if not isinstance(source, Mapping):
        raise ValueError("each bonded metal site requires ORCA or published parameter provenance")
    kind = source.get("method")
    if kind == "orca" and all(isinstance(source.get(key), str) and source[key].strip() for key in ("hessian", "esp")):
        return dict(source)
    if kind == "published" and isinstance(source.get("reference"), str) and source["reference"].strip():
        return dict(source)
    raise ValueError("bonded metal provenance needs method 'orca' with hessian and esp, or 'published' with reference")


def _site_specs(parameters, cluster_map, metals, contacts):
    specs = {}
    declared = parameters.get("metal_sites", [])
    if not isinstance(declared, list):
        raise ValueError("metal_sites must be a list of bonded parameter declarations")
    for site in declared:
        if not isinstance(site, Mapping):
            raise ValueError("metal_sites must contain objects")
        center = site.get("metal")
        donors = site.get("donors")
        if type(center) is not int or cluster_map.get(center) not in metals or cluster_map[center] in specs:
            raise ValueError("metal site must address a unique mapped metal by zero-based cluster index")
        if (
            not isinstance(donors, list) or not donors
            or any(type(donor) is not int or donor not in cluster_map or donor == center for donor in donors)
            or len(set(donors)) != len(donors)
        ):
            raise ValueError("bonded metal site needs distinct mapped donor indices")
        metal = cluster_map[center]
        mapped = sorted(cluster_map[donor] for donor in donors)
        if len(set(mapped)) != len(mapped) or metal in mapped:
            raise ValueError("bonded metal donor mappings must be distinct from each other and the center")
        for donor in mapped:
            if pair(metal, donor) not in contacts:
                raise ValueError(f"metal site {center} uses a donor absent from the annotated or cluster contacts")
        specs[metal] = (mapped, _provenance(site), site)
    return specs


def _validate_site_terms(parameters, cluster_map, bonds, angles, specs):
    """Require positive fitted springs for the complete added bond/angle graph."""
    for name, targets, coordinate, strength, maximum in (
        ("bonds", bonds, "length_angstrom", "k_kcal_mol_angstrom2", float("inf")),
        ("angles", angles, "angle_degrees", "k_kcal_mol_rad2", 180),
    ):
        fitted = {
            canonical(tuple(cluster_map[index] for index in term["atoms"])): term
            for term in parameters.get(name, []) if all(index in cluster_map for index in term["atoms"])
        }
        for key in sorted(targets):
            if key not in fitted:
                raise ValueError(f"bonded metal site lacks a fitted term in {name} for topology atoms {key}")
            value, force_constant = (float(fitted[key][field]) for field in (coordinate, strength))
            if not all(isfinite(item) for item in (value, force_constant)) or not 0 < value <= maximum or force_constant <= 0:
                raise ValueError(f"bonded metal term in {name} needs a positive equilibrium value and curvature at {key}")

    charges = {row["atom"]: float(row["charge_e"]) for row in parameters.get("charges", [])}
    for _, _, site in specs.values():
        shell = {site["metal"], *site["donors"]}
        scope = site.get("charge_atoms")
        if scope is not None and (
            not isinstance(scope, list) or any(type(atom) is not int for atom in scope)
            or len(set(scope)) != len(scope) or not shell.issubset(scope)
        ):
            raise ValueError("metal charge_atoms must contain the metal and every donor as distinct cluster indices")
        required = shell if scope is None else scope
        if any(atom not in cluster_map or atom not in charges or not isfinite(charges[atom]) for atom in required):
            raise ValueError("bonded metal requires fitted finite charges for the metal, donors, and declared charge scope")
        if "total_charge_e" in site and not isclose(
            sum(charges[atom] for atom in required), float(site["total_charge_e"]), rel_tol=0, abs_tol=1e-5,
        ):
            raise ValueError("bonded metal fitted charges do not conserve the declared site charge")


def apply_metal_models(
    topology, contacts, explicit_covalent, source_atoms, cluster_map, parameters, metal_model,
    metal_site_models, bond_coordination,
):
    """Install only parameterized metal bonds on the native OpenMM topology."""
    if not isinstance(metal_model, str) or metal_model not in _MODES or (bond_coordination and metal_model == "nonbonded"):
        raise ValueError("metal_model must be auto, nonbonded or bonded and agree with bond_coordination")
    requested = "bonded" if bond_coordination else metal_model
    overrides = {} if metal_site_models is None else metal_site_models
    if not isinstance(overrides, Mapping) or any(
        type(index) is not int or index < 1 or not isinstance(mode, str) or mode not in _MODES
        for index, mode in overrides.items()
    ):
        raise ValueError("metal_site_models must map one-based model atom indices to auto, nonbonded or bonded")
    atoms = list(topology.atoms())
    metals = {atom.index for atom in atoms if is_metal(atom)}
    source_indices = {index: source_atoms.get(index, {}).get("model_atom_index") for index in metals}
    if unknown := overrides.keys() - set(source_indices.values()):
        raise ValueError(f"metal_site_models addresses nonmetal or unselected model atoms: {sorted(unknown)}")
    sites = _site_specs(parameters, cluster_map, metals, contacts)
    report = []
    bonds = set()
    for index in sorted(metals):
        source_index = source_indices[index]
        neighboring = sorted(second if first == index else first for first, second in contacts if index in (first, second))
        mode = overrides.get(source_index, requested)
        declaration = sites.get(index)
        covalent = {edge for edge in explicit_covalent if index in edge}
        if mode == "nonbonded" and declaration:
            raise ValueError(f"nonbonded metal {source_index} conflicts with a bonded parameter declaration")
        if not declaration and (
            (mode == "bonded" and (neighboring or source_index in overrides)) or (mode == "auto" and covalent)
        ):
            raise ValueError(f"metal {source_index} requires explicitly mapped metal_sites parameters for a bonded model")
        donors, provenance, _ = declaration if declaration else ([], {"method": "parent_forcefield"}, None)
        selected = {pair(index, donor) for donor in donors}
        if declaration and covalent - selected:
            raise ValueError(f"bonded metal {source_index} omits explicitly covalent structural links")
        bonds.update(selected)
        report.append({
            "atom_index": index, "source": source_atoms.get(index), "element": atoms[index].element.symbol,
            "requested_model": mode, "model": "bonded" if declaration else "nonbonded",
            "contacts": neighboring, "donors": donors, "parameter_provenance": provenance,
            "explicit_covalent_contacts": len(covalent),
        })

    if not bonds:
        return MetalPlan(requested, report, set(), set())
    for first, second in bonds:
        if first in metals and second in metals and any(
            center not in sites or partner not in sites[center][0] for center, partner in ((first, second), (second, first))
        ):
            raise ValueError("a metal–metal bond must be declared by both bonded metal sites")

    neighbors = [set() for _ in atoms]
    for first, second in bonds | {pair(first.index, second.index) for first, second in topology.bonds()}:
        neighbors[first].add(second)
        neighbors[second].add(first)
    angles = {
        (first, center, second)
        for center, adjacent in enumerate(neighbors)
        for first, second in combinations(sorted(adjacent), 2)
        if pair(first, center) in bonds or pair(center, second) in bonds
    }
    _validate_site_terms(parameters, cluster_map, bonds, angles, sites)
    for first, second in sorted(bonds):
        topology.addBond(atoms[first], atoms[second])
    return MetalPlan(requested, report, bonds, angles)
