"""Apply wwPDB assembly operators and filter disconnected crystallization additives."""

from __future__ import annotations

from collections import defaultdict

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from .preparation import _address, _coordinates, _records, _residue_id
from .structures import _category


_COMMON_ADDITIVES = {"GOL", "EDO", "PEG", "PG4", "PGE", "P6G", "1PE", "MPD", "DMS", "MES", "TRS"}
_PROTEIN_OR_NUCLEIC = {"protein", "modified_amino_acid", "other_polymer"}
_STRONG_LINK = {gemmi.ConnectionType.Covale, gemmi.ConnectionType.Disulf, gemmi.ConnectionType.MetalC}


def _operators(assembly):
    return [
        {"chains": list(group.chains), "label_asym_ids": list(group.subchains),
         "operators": [{"id": op.name, "matrix": op.transform.mat.tolist(),
                        "translation_angstrom": op.transform.vec.tolist()} for op in group.operators]}
        for group in assembly.generators
    ]


def _connection_key(conn, resolver):
    return conn.type.name, frozenset(resolver(_address(a)) for a in (conn.partner1, conn.partner2))


def select_assembly(structure, assembly_id, diagnostics, original, bond_orders):
    """Use Gemmi's connection-aware assembly transform and recover each source index."""
    assembly_id = str(assembly_id)
    matches = [entry for entry in structure.assemblies if entry.name == assembly_id]
    if len(matches) != 1:
        available = ", ".join(entry.name for entry in structure.assemblies) or "(none)"
        raise ValueError(f"biological assembly {assembly_id!r} is unavailable or ambiguous. Available: {available}")
    assembly = matches[0]
    groups = _operators(assembly)
    author_determined = assembly.author_determined
    software_determined = assembly.software_determined
    method = gemmi.HowToNameCopiedChain.AddNumber
    source_copy = gemmi.make_assembly(assembly, structure[0], method)
    expected = [(ch.name, str(r.seqid), r.name, a.name, a.altloc, a.serial, _coordinates(a))
                for ch, r, a in _records(source_copy)]
    del source_copy
    if not expected:
        raise ValueError(f"biological assembly {assembly_id!r} contains no matching atoms")
    expected_orders = {
        _connection_key(conn, lambda address: address): bond_orders[conn.name]
        for conn in structure.connections if conn.name in bond_orders
    }
    original_connections = [conn.name for conn in structure.connections]
    structure.transform_to_assembly(assembly_id, method, merge_dist=0)
    if structure[0].count_atom_sites() != len(expected):
        raise RuntimeError("Gemmi assembly remapping produced a different number of indexed atoms")
    links_resolver = defaultdict(set)
    copy_counts = defaultdict(set)
    for row, (chain, residue, atom) in zip(expected, _records(structure[0]), strict=True):
        identity = (chain.name, str(residue.seqid), residue.name, atom.name, atom.altloc)
        if row[:5] != identity or _coordinates(atom) != row[6] or row[5] not in original:
            raise RuntimeError("Gemmi assembly transform and source lineage disagree at a copied atom")
        atom.serial = row[5]
        old = original[atom.serial]
        source_address = tuple(old[key] for key in ("chain", "residue", "resname", "atom", "altloc"))
        links_resolver[(*identity[:4], old["altloc"])].add(source_address)
        links_resolver[(*identity[:4], None)].add((*source_address[:4], None))
        copy_counts[chain.name].add(old["chain"])
    if any(len(sources) != 1 for sources in copy_counts.values()):
        raise RuntimeError("an assembled chain combines multiple author chain names")

    for conn in structure.connections:
        first, second = (_address(endpoint) for endpoint in (conn.partner1, conn.partner2))
        parents = [links_resolver[first], links_resolver[second]]
        if all(len(choices) == 1 for choices in parents):
            key = conn.type.name, frozenset(next(iter(choices)) for choices in parents)
            if key in expected_orders:
                bond_orders[conn.name] = expected_orders[key]
        elif conn.type in _STRONG_LINK:
            diagnostics.append({"code": "unresolved_assembly_connection_lineage", "connection": conn.name})
    return {
        "id": assembly_id, "selection": "deposited_biological_assembly",
        "author_determined": author_determined, "software_determined": software_determined,
        "generators": groups, "atom_copies": len(expected),
        "chains": [{"prepared_chain": chain, "source_author_chain": next(iter(sources))}
                   for chain, sources in sorted(copy_counts.items())],
        "source_connections": original_connections,
        "prepared_connections": [conn.name for conn in structure.connections],
    }


def _spatial_lookup(model):
    keys, coords, categories = [], [], {}
    for chain, residue, atom in _records(model):
        if atom.element.is_hydrogen:
            continue
        key = _residue_id(chain, residue)
        categories[key] = _category(residue)
        keys.append(key)
        coords.append(_coordinates(atom))
    return cKDTree(coords) if coords else None, keys, categories


def _chemical_environment(residue, key, spatial):
    tree, keys, categories = spatial
    if tree is None:
        return []
    coordinates = np.asarray([_coordinates(a) for a in residue if not a.element.is_hydrogen])
    nearby = tree.query_ball_point(coordinates, r=3.5) if len(coordinates) else []
    neighbors = {keys[index] for selected in nearby for index in selected}
    neighbors.discard(key)
    strong = {neighbor for neighbor in neighbors if categories[neighbor] == "metal"
              or (categories[neighbor] == "ligand" and neighbor[2] not in _COMMON_ADDITIVES)}
    polymers = {neighbor for neighbor in neighbors if categories[neighbor] in _PROTEIN_OR_NUCLEIC}
    return sorted(strong | (polymers if len(polymers) >= 3 else set()))


def _name_set(values):
    if isinstance(values, str) or any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("component selections must be a sequence of nonempty CCD identifiers")
    return {value.strip().upper() for value in values}


def filter_additives(structure, policy, remove, keep, diagnostics):
    if policy not in ("preserve", "remove-crystallization"):
        raise ValueError("additive policy must be 'preserve' or 'remove-crystallization'")
    remove, keep = _name_set(remove), _name_set(keep)
    if conflicting := remove & keep:
        raise ValueError(f"conflicting component removal and protection: {sorted(conflicting)}")
    model = structure[0]
    names = {residue.name for chain in model for residue in chain}
    if unknown := remove - names:
        raise ValueError(f"components requested for removal are absent: {sorted(unknown)}")
    linked = {_address(endpoint)[:3] for connection in structure.connections if connection.type in _STRONG_LINK
              for endpoint in (connection.partner1, connection.partner2)}
    spatial = _spatial_lookup(model)
    removed = []
    discarded = set()
    for chain in model:
        for index in reversed(range(len(chain))):
            residue = chain[index]
            key = _residue_id(chain, residue)
            if residue.name in keep:
                continue
            explicit = residue.name in remove
            candidate = residue.name in _COMMON_ADDITIVES and policy == "remove-crystallization"
            if not (explicit or candidate):
                continue
            category = _category(residue)
            if key in linked or category in _PROTEIN_OR_NUCLEIC:
                reason = "deposited_chemical_link" if key in linked else "polymer"
                if explicit:
                    raise ValueError(f"cannot remove protected component {key}: {reason}")
                diagnostics.append({"code": "protected_crystallization_component", "residue": key, "reason": reason})
                continue
            if not explicit:
                neighboring = _chemical_environment(residue, key, spatial)
                if neighboring:
                    diagnostics.append({"code": "protected_crystallization_component", "residue": key,
                                        "reason": "local_binding_environment", "nearby_residues": neighboring})
                    continue
            removed.append({"chain": key[0], "residue": key[1], "resname": key[2],
                            "reason": "explicit_component_selection" if explicit else "disconnected_common_additive",
                            "source_model_atom_indices": [atom.serial for atom in residue]})
            discarded.add(key)
            del chain[index]
    for index in reversed(range(len(structure.connections))):
        conn = structure.connections[index]
        if any(_address(endpoint)[:3] in discarded for endpoint in (conn.partner1, conn.partner2)):
            del structure.connections[index]
    structure.remove_empty_chains()
    return sorted(removed, key=lambda row: (row["chain"], row["residue"], row["resname"]))
