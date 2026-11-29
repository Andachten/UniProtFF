"""Prepare experimental coordinates without inventing unresolved polymer sequence."""

from __future__ import annotations

from collections import Counter, defaultdict
from importlib.metadata import version
from io import StringIO
from math import dist, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import gemmi
import numpy as np
from openmm import Platform, unit

from ._ncaa_geometry import REPAIRABLE_NCAA, load_ncaa_geometry, reconstruct_fragments, unobserved_ncaa
from .storage import digest_file
from .structures import _altloc, _category, _read_model, _same_atom_identity


_PEPTIDE_PORTS = {"CRO": ("N1", "C3")}


def _residue_id(chain, residue):
    return chain.name, str(residue.seqid), residue.name


def _identity(chain, residue, atom):
    ch, seq, name = _residue_id(chain, residue)
    return {"chain": ch, "residue": seq, "resname": name, "atom": atom.name,
            "altloc": _altloc(atom.altloc) or None}


def _address(address):
    return (address.chain_name, str(address.res_id.seqid), address.res_id.name, address.atom_name,
            _altloc(address.altloc) or None)


def _coordinates(atom):
    return atom.pos.x, atom.pos.y, atom.pos.z


def _records(model):
    for chain in model:
        for residue in chain:
            for atom in residue:
                yield chain, residue, atom


def _source_connections(structure, model, diagnostics):
    """Represent serial-indexed PDB bonds by mmCIF-compatible atom addresses."""
    by_serial = defaultdict(list)
    for chain, residue, atom in _records(model):
        by_serial[atom.serial].append((chain, residue, atom))
    existing = {
        frozenset((_address(conn.partner1), _address(conn.partner2))): conn.name
        for conn in structure.connections if conn.asu != gemmi.Asu.Different
    }
    order = {}
    for serial, partners in structure.conect_map.items():
        for other, count in Counter(partners).items():
            if serial == other:
                continue
            if len(by_serial[serial]) != 1 or len(by_serial[other]) != 1:
                diagnostics.append({"code": "unresolved_source_conect", "serials": [serial, other]})
                continue
            endpoints = [by_serial[value][0] for value in (serial, other)]
            addresses = [gemmi.AtomAddress(ch.name, res.seqid, res.name, a.name, a.altloc)
                         for ch, res, a in endpoints]
            key = frozenset(map(_address, addresses))
            name = existing.get(key)
            if name is None:
                conn = gemmi.Connection()
                conn.name = name = f"uniprotff_conect_{min(serial, other)}_{max(serial, other)}"
                conn.type = (gemmi.ConnectionType.MetalC if any(row[2].element.is_metal for row in endpoints)
                             else gemmi.ConnectionType.Covale)
                conn.asu = gemmi.Asu.Same
                conn.partner1, conn.partner2 = addresses
                conn.reported_distance = dist(*(_coordinates(row[2]) for row in endpoints))
                structure.connections.append(conn)
                existing[key] = name
            order[name] = max(order.get(name, 1), min(3, count))
    return order


def _peptide_residue(residue):
    return gemmi.find_tabulated_residue(residue.name).is_amino_acid()


def _site_distance(first, second, name_a, name_b):
    return [dist(_coordinates(a), _coordinates(b)) for a in first if a.name == name_a
            for b in second if b.name == name_b
            if not (_altloc(a.altloc) and _altloc(b.altloc)) or a.altloc == b.altloc]


def _break_status(left, right, explicitly_linked):
    if explicitly_linked:
        return None, "explicit_peptide"
    _, carbon = _PEPTIDE_PORTS.get(left.name, ("N", "C"))
    nitrogen, _ = _PEPTIDE_PORTS.get(right.name, ("N", "C"))
    distances = _site_distance(left, right, carbon, nitrogen)
    if distances and max(distances) <= 1.95:
        warning = distances if min(distances) < 0.95 else None
        return None, warning
    if distances and min(distances) > 1.95:
        return "discontinuous_backbone", distances
    if distances:
        raise ValueError("peptide continuity differs across alternate conformations or contains overlapping atoms")
    both_present = any(atom.name == carbon for atom in left) and any(atom.name == nitrogen for atom in right)
    if both_present:
        raise ValueError("the two peptide endpoints have incompatible alternate-location labels")
    label_gap = left.label_seq is not None and right.label_seq is not None and right.label_seq - left.label_seq > 1
    alpha = _site_distance(left, right, "CA", "CA")
    if label_gap or (alpha and min(alpha) > 5.0):
        return "sequence_or_alpha_carbon_gap", alpha
    if alpha and min(alpha) >= 2.6 and max(alpha) <= 4.5:
        return None, "adjacent_alpha_carbons_with_unobserved_endpoint"
    raise ValueError("the missing peptide endpoint has insufficient independent backbone anchors")


def _split_peptide_breaks(structure, diagnostics):
    model = structure[0]
    existing_names = {chain.name for chain in model}
    rebuilt = gemmi.Model(model.num)
    splits = []
    moved = {}
    new_subchains = defaultdict(set)
    peptide_bonds = set()
    for edge in structure.connections:
        if edge.type != gemmi.ConnectionType.Covale or edge.asu == gemmi.Asu.Different:
            continue
        first, second = (_address(endpoint) for endpoint in (edge.partner1, edge.partner2))
        first_n, first_c = _PEPTIDE_PORTS.get(first[2], ("N", "C"))
        second_n, second_c = _PEPTIDE_PORTS.get(second[2], ("N", "C"))
        if first[4] is None and second[4] is None and (
            (first[3], second[3]) in ((first_c, second_n), (first_n, second_c))
        ):
            peptide_bonds.add(frozenset((first[:3], second[:3])))
    preceding_records = {}
    residue_counts = Counter(_residue_id(chain, residue) for chain in model for residue in chain)

    def new_chain_name(author):
        index = 2
        while (name := f"{author or 'chain'}_part{index}") in existing_names:
            index += 1
        existing_names.add(name)
        return name

    for chain in model:
        peptides = [residue for residue in chain if _peptide_residue(residue)]
        prior = preceding_records.get(chain.name)
        initial_name = chain.name
        if prior is not None and peptides:
            initial_name = new_chain_name(chain.name)
            splits.append({
                "chain": chain.name, "left": prior[0], "right": str(peptides[0].seqid),
                "left_prepared_chain": prior[1], "right_prepared_chain": initial_name,
                "reason": "distinct_peptide_chain_records", "observed_compatible_distances_angstrom": None,
            })
        current = gemmi.Chain(initial_name)
        previous = None
        for residue in chain:
            if previous is not None and _peptide_residue(residue):
                pair = frozenset((_residue_id(chain, previous), _residue_id(chain, residue)))
                try:
                    reason, evidence = _break_status(previous, residue, pair in peptide_bonds)
                except ValueError as exc:
                    raise ValueError(f"{chain.name}:{previous.seqid}–{residue.seqid}: {exc}") from exc
                if reason is not None:
                    rebuilt.add_chain(current)
                    following = new_chain_name(chain.name)
                    splits.append({
                        "chain": chain.name,
                        "left": str(previous.seqid), "right": str(residue.seqid),
                        "left_prepared_chain": current.name, "right_prepared_chain": following,
                        "reason": reason, "observed_compatible_distances_angstrom": evidence,
                    })
                    current = gemmi.Chain(following)
                elif isinstance(evidence, list):
                    diagnostics.append({"code": "short_observed_peptide_distance", "chain": chain.name,
                                        "left": str(previous.seqid), "right": str(residue.seqid),
                                        "distances_angstrom": evidence})
            original = residue.clone()
            if current.name != chain.name:
                key = _residue_id(chain, residue)
                if residue_counts[key] > 1:
                    raise ValueError(f"ambiguous split residue identity {key}")
                moved[key] = current.name
                if residue.subchain:
                    original.subchain = f"{current.name}_{residue.subchain}"
                    new_subchains[residue.subchain].add(original.subchain)
            current.add_residue(original)
            previous = residue if _peptide_residue(residue) else None
        if len(current):
            rebuilt.add_chain(current)
        if peptides:
            preceding_records[chain.name] = (str(peptides[-1].seqid), current.name)
    if splits:
        for conn in structure.connections:
            if new_chain := moved.get(_address(conn.partner1)[:3]):
                address = conn.partner1
                address.chain_name = new_chain
                conn.partner1 = address
            if new_chain := moved.get(_address(conn.partner2)[:3]):
                address = conn.partner2
                address.chain_name = new_chain
                conn.partner2 = address
        for entity in structure.entities:
            extra = {new for old in entity.subchains for new in new_subchains.get(old, ())}
            if extra:
                entity.subchains = entity.subchains + sorted(extra)
        del structure[0]
        structure.add_model(rebuilt)
    return splits


def _selected_atoms(residue, preferred):
    scores = Counter()
    for atom in residue:
        if label := _altloc(atom.altloc):
            scores[label] += atom.occ
    selected = preferred if preferred in scores else min(scores, key=lambda label: (-scores[label], label), default="")
    return [atom for atom in residue if (not _altloc(atom.altloc) or atom.altloc == selected)
            and not atom.element.is_hydrogen], selected


def _model_projection(model, preferred):
    projected = gemmi.Structure()
    out = gemmi.Model(1)
    projected_residues = {}
    for chain_no, chain in enumerate(model, start=1):
        segment_number = 1
        segment = gemmi.Chain(f"{chain_no}_{segment_number}")
        for seq_no, residue in enumerate(chain, start=1):
            info = gemmi.find_tabulated_residue(residue.name)
            if not info.is_standard() or not (info.is_amino_acid() or info.is_nucleic_acid()):
                if len(segment):
                    out.add_chain(segment)
                    segment_number += 1
                    segment = gemmi.Chain(f"{chain_no}_{segment_number}")
                continue
            atoms, selected = _selected_atoms(residue, preferred)
            if not atoms:
                continue
            if len({atom.name for atom in atoms}) != len(atoms):
                raise ValueError(f"ambiguous heavy-atom identity in {chain.name}:{residue.seqid} altloc {selected!r}")
            r = gemmi.Residue()
            r.name, r.seqid, r.het_flag = residue.name, gemmi.SeqId(seq_no, " "), "A"
            for atom in atoms:
                clone = atom.clone()
                clone.altloc = "\0"
                r.add_atom(clone)
            segment.add_residue(r)
            projected_residues[(segment.name, str(seq_no))] = (chain, residue, atoms, selected)
        if len(segment):
            out.add_chain(segment)
    projected.add_model(out)
    projected.setup_entities()
    return projected, projected_residues


def _terminal_residues(structure):
    outgoing = {_address(endpoint)[:3]
                for conn in structure.connections
                if conn.type == gemmi.ConnectionType.Covale and conn.asu != gemmi.Asu.Different
                for endpoint in (conn.partner1, conn.partner2)
                if endpoint.atom_name == "C"}
    return {
        _residue_id(chain, proteins[-1])
        for chain in structure[0] if (proteins := [r for r in chain if _peptide_residue(r)])
        if _residue_id(chain, proteins[-1]) not in outgoing
    }


def _anchored(atoms):
    positions = np.array([_coordinates(atom) for atom in atoms], dtype=float)
    return len(positions) >= 3 and np.linalg.matrix_rank(positions - positions.mean(axis=0), tol=0.15) >= 2


def _terminal_oxt(atoms):
    """Place a new planar carboxylate oxygen opposite the observed carbonyl O."""
    anchors = {atom.name: np.asarray(_coordinates(atom)) for atom in atoms}
    if not {"CA", "C", "O"} <= anchors.keys():
        raise ValueError("the terminal carboxyl plane needs observed CA, C and O coordinates")
    carbon = anchors["C"]
    axis, oxygen = anchors["CA"] - carbon, anchors["O"] - carbon
    length = np.linalg.norm(axis)
    if length < 0.8 or np.linalg.norm(oxygen) < 0.8:
        raise ValueError("overlapping atoms in the observed terminal carboxyl")
    axis /= length
    orthogonal = oxygen - np.dot(axis, oxygen) * axis
    span = np.linalg.norm(orthogonal)
    if span < 0.15:
        raise ValueError("the observed CA, C and O do not define a stable carboxyl plane")
    theta = np.deg2rad(117.0)
    direction = np.cos(theta) * axis - np.sin(theta) * orthogonal / span
    return carbon + 1.25 * direction


def _protected_atoms(structure):
    return {
        _address(endpoint)
        for c in structure.connections if c.type in (gemmi.ConnectionType.Covale, gemmi.ConnectionType.MetalC,
                                                     gemmi.ConnectionType.Disulf)
        for endpoint in (c.partner1, c.partner2)
    }


def _repair_modified_atoms(structure, source, ccd_path, diagnostics):
    residues = [(chain, residue) for chain in structure[0] for residue in chain if residue.name in REPAIRABLE_NCAA]
    if not residues:
        return []
    templates, unavailable = load_ncaa_geometry(source, {residue.name for _, residue in residues}, ccd_path)
    protected = _protected_atoms(structure)
    occupied = [(_residue_id(chain, residue), _altloc(atom.altloc), atom)
                for chain, residue, atom in _records(structure[0])
                if not atom.element.is_hydrogen and atom.occ > 0]
    added_sites, added, pending = [], [], []
    for chain, residue in residues:
        key = _residue_id(chain, residue)
        location = dict(zip(("chain", "residue", "resname"), key, strict=True))
        if residue.name not in templates:
            diagnostics.append({"code": "ncaa_repair_template_unavailable", **location,
                                "detail": unavailable[residue.name]})
            continue
        template = templates[residue.name]
        labels = sorted({_altloc(atom.altloc) for atom in residue if _altloc(atom.altloc)}) or [""]
        for label in labels:
            atoms, _ = _selected_atoms(residue, label)
            observed = {}
            invalid = []
            for atom in atoms:
                name = template.aliases.get(atom.name, atom.name)
                if name not in template.elements:
                    continue
                if atom.occ <= 0 or name in observed or atom.element != template.elements[name]:
                    invalid.append(atom.name)
                observed[name] = atom
            identity = {**location, "altloc": label or None}
            if invalid:
                diagnostics.append({"code": "ncaa_repair_requires_evidence", **identity, "atoms": sorted(invalid),
                                    "reason": "ambiguous_identity_element_or_zero_occupancy"})
                continue
            if not observed:
                diagnostics.append({"code": "ncaa_repair_requires_evidence", **identity,
                                    "reason": "no_observed_template_atoms"})
                continue
            anchor_positions = {name: np.asarray(_coordinates(atom)) for name, atom in observed.items()}
            excluded = {template.aliases.get(address[3], address[3])
                        for address in protected if address[:3] == key and address[4] in (None, label)}
            if "" in excluded:
                excluded.update(template.elements.keys() - observed.keys())
            for fragment in reconstruct_fragments(template, anchor_positions, excluded):
                positions = fragment.pop("positions", None)
                if positions is None:
                    diagnostics.append({"code": "ncaa_repair_requires_evidence", **identity, **fragment})
                    continue
                if clash := _modified_atom_overlap(template, key, label, observed, positions, occupied, added_sites):
                    diagnostics.append({"code": "ncaa_repair_requires_evidence", **identity, **fragment,
                                        "reason": "rebuilt_heavy_atom_overlap", "overlap": clash})
                    continue
                anchors = [observed[name] for name in fragment["anchors"]]
                occupancy = min((atom.occ for atom in atoms if _altloc(atom.altloc) == label and atom.occ > 0), default=1.0)
                for name, coordinates in positions.items():
                    site = gemmi.Atom()
                    site.name, site.element = name, template.elements[name]
                    site.pos, site.altloc = gemmi.Position(*coordinates), label or "\0"
                    site.occ, site.b_iso = occupancy, float(np.mean([atom.b_iso for atom in anchors]))
                    pending.append((residue, site))
                    added_sites.append((key, label, site))
                    added.append({
                        **identity, "atom": name, "method": "wwPDB CCD ideal geometry, proper local rigid fit",
                        "reason": "modified_residue_template", "position_angstrom": coordinates.tolist(),
                        "template_path": str(template.path), "template_sha256": template.sha256,
                        "anchor_atoms": fragment["anchors"], "anchor_rmsd_angstrom": fragment["anchor_rmsd_angstrom"],
                        "stereocenters": template.chiral_centers, "ccd_neighbors": sorted(template.neighbors[name]),
                        "stereochemistry_validation": "RDKit CIP for the CCD and signed volume for the rebuilt center",
                    })
    for residue, site in pending:
        residue.add_atom(site)
    return added


def _modified_atom_overlap(template, key, label, observed, positions, occupied, added):
    """Screen new heavy atoms for covalent-scale overlaps beyond their CCD bonds."""
    environment = [(identity, altloc, atom) for sequence in (occupied, added) for identity, altloc, atom in sequence
                   if not (identity == key and altloc and label and altloc != label)]
    if not environment:
        return None
    coordinates = np.asarray([_coordinates(atom) for _, _, atom in environment])
    radii = np.asarray([atom.element.covalent_r for _, _, atom in environment])
    for name, position in positions.items():
        distances = np.linalg.norm(coordinates - position, axis=1)
        for index in np.flatnonzero(distances < 0.75 * (radii + template.elements[name].covalent_r)):
            identity, _, other = environment[index]
            if identity == key and any(
                other.serial > 0 and other.serial == observed[neighbor].serial
                for neighbor in template.neighbors[name] & observed.keys()
            ):
                continue
            return {"atom": name, "other": [*identity, other.name],
                    "distance_angstrom": float(distances[index])}
    return None


def _repair_atoms(structure, repair, cap, diagnostics, seed, *, allowed_residues=None):
    try:
        from pdbfixer import PDBFixer
    except ImportError as exc:
        raise RuntimeError("heavy-atom repair requires the project-local PDBFixer installation") from exc

    terminal = _terminal_residues(structure)
    protected = _protected_atoms(structure)
    labels = {label for chain, residue, a in _records(structure[0]) if (label := _altloc(a.altloc))
              and (allowed_residues is None or _residue_id(chain, residue) in allowed_residues)}
    added = []
    completed = set()
    for requested in ("", *sorted(labels)):
        projected, mapped = _model_projection(structure[0], requested)
        if not mapped:
            continue
        fixer = PDBFixer(pdbxfile=StringIO(projected.make_mmcif_document().as_string()),
                         platform=Platform.getPlatformByName("Reference"))
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        pending = {}
        for candidates, enabled, purpose in (
            (fixer.missingAtoms, repair, "standard_residue_template"),
            (fixer.missingTerminals, cap, "native_free_termini"),
        ):
            for residue in list(candidates):
                chain, original, atoms, label = mapped[(residue.chain.id, residue.id)]
                key = _residue_id(chain, original)
                if not enabled or (requested and label != requested) or (*key, label) in completed or (
                    allowed_residues is not None and key not in allowed_residues
                ):
                    del candidates[residue]
                    continue
                if purpose == "native_free_termini" and key not in terminal:
                    del candidates[residue]
                    continue
                observed_names = {atom.name for atom in atoms}
                slots = {(item if isinstance(item, str) else item.name): item for item in candidates[residue]}
                names = sorted(set(slots) - observed_names)
                missing = [name for name in names
                           if (*key, name, label or None) in protected or (*key, name, None) in protected]
                if missing or (names and not _anchored(atoms)):
                    diagnostics.append({"code": "missing_atoms_require_evidence", "chain": key[0], "residue": key[1],
                                        "resname": key[2], "atoms": names, "altloc": label or None,
                                        "reason": ("deposited_link_endpoint_unobserved" if missing else "underconstrained_frame")})
                    del candidates[residue]
                    continue
                terminal_position = None
                if "OXT" in names and purpose == "native_free_termini":
                    try:
                        terminal_position = _terminal_oxt(atoms)
                    except ValueError as exc:
                        diagnostics.append({"code": "terminal_carboxyl_requires_evidence", "chain": key[0],
                                            "residue": key[1], "resname": key[2], "altloc": label or None,
                                            "reason": str(exc)})
                        names.remove("OXT")
                candidates[residue] = [slots[name] for name in names]
                occupancy = min((old.occ for old in atoms if _altloc(old.altloc) == label), default=1.0)
                b_factor = float(np.mean([old.b_iso for old in atoms]))
                for name in names:
                    position = terminal_position if name == "OXT" else None
                    pending[(residue.chain.id, residue.id, name)] = (
                        chain, original, label, purpose, occupancy, b_factor, position,
                    )
        if not pending:
            continue
        fixer.addMissingAtoms(seed=seed)
        positions = fixer.positions.value_in_unit(unit.angstrom)
        for atom in fixer.topology.atoms():
            entry = pending.pop((atom.residue.chain.id, atom.residue.id, atom.name), None)
            if entry is None:
                continue
            chain, residue, label, purpose, occupancy, b_factor, planned_position = entry
            site = gemmi.Atom()
            site.name, site.element = atom.name, gemmi.Element(atom.element.atomic_number)
            site.pos = gemmi.Position(*(positions[atom.index] if planned_position is None else planned_position))
            site.altloc = label or "\0"
            site.occ, site.b_iso = occupancy, b_factor
            residue.add_atom(site)
            method = (f"PDBFixer {version('pdbfixer')}" if planned_position is None
                      else "trigonal carboxylate placement from observed CA, C and O")
            added.append({**_identity(chain, residue, site), "method": method,
                          "reason": purpose, "position_angstrom": list(_coordinates(site))})
        if pending:
            raise RuntimeError(f"PDBFixer did not recover the requested atom slots {sorted(pending)}")
        completed.update((row["chain"], row["residue"], row["resname"], row["altloc"] or "") for row in added)
    return added


def _retain_connection_orders(document, orders):
    block = document.sole_block()
    ids = block.find_values("_struct_conn.id")
    if not ids:
        return
    loop = ids.get_loop()
    name = "_struct_conn.pdbx_value_order"
    if name not in loop.tags:
        loop.add_columns([name], "?")
    values = block.find_values(name)
    for i, conn_id in enumerate(ids):
        conn_id = gemmi.cif.as_string(conn_id)
        if conn_id in orders:
            values[i] = orders[conn_id]


def _recorded_orders(source):
    if source.suffix.lower() not in {".cif", ".mmcif", ".pdbx", ".gz"}:
        return {}
    try:
        block = gemmi.cif.read(str(source)).sole_block()
    except (RuntimeError, ValueError):
        return {}
    return {gemmi.cif.as_string(row[0]): gemmi.cif.as_string(row[1])
            for row in block.find("_struct_conn.", ["id", "pdbx_value_order"]) if row[1] not in (".", "?")}


def _retain_unobserved_connection_endpoints(block, structure):
    """Retain declared names and alternate labels, even for sites without coordinates."""
    rows = block.find_values("_struct_conn.id")
    if not rows:
        return
    loop = rows.get_loop()
    connections = {connection.name: connection for connection in structure.connections}
    alt_tags = [f"_struct_conn.pdbx_ptnr{side}_label_alt_id" for side in (1, 2)]
    missing = [tag for tag in alt_tags if tag not in loop.tags]
    if missing:
        loop.add_columns(missing, "?")
    names = [block.find_values(f"_struct_conn.ptnr{side}_label_atom_id") for side in (1, 2)]
    labels = [block.find_values(tag) for tag in alt_tags]
    for index, identifier in enumerate(rows):
        if connection := connections.get(gemmi.cif.as_string(identifier)):
            for endpoint, name, label in zip((connection.partner1, connection.partner2), names, labels, strict=True):
                if endpoint.atom_name and name and gemmi.cif.is_null(name[index]):
                    name[index] = gemmi.cif.quote(endpoint.atom_name)
                label[index] = gemmi.cif.quote(altloc) if (altloc := _altloc(endpoint.altloc)) else "?"


def _write_coordinates(structure, path, order):
    document = structure.make_mmcif_document()
    block = document.sole_block()
    columns = [block.find_values(f"_atom_site.Cartn_{axis}") for axis in "xyz"]
    for i, (_, _, atom) in enumerate(_records(structure[0])):
        for column, coordinate in zip(columns, _coordinates(atom), strict=True):
            column[i] = format(coordinate, ".17g")
    _retain_unobserved_connection_endpoints(block, structure)
    _retain_connection_orders(document, order)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepared-", dir=path.parent) as staging:
        stage = Path(staging) / "structure.cif"
        document.write_file(str(stage))
        stage.replace(path)


def prepare_structure(
    source: Path,
    output: Path,
    *,
    model_number: int = 1,
    repair_missing_atoms: bool = True,
    cap_breaks: bool = True,
    assembly: str | None = None,
    additive_policy: str = "preserve",
    remove_components: tuple[str, ...] = (),
    keep_components: tuple[str, ...] = (),
    seed: int = 208271,
    ccd_path: Path | None = None,
) -> dict:
    """Repair supported atom slots and create native charged termini across peptide gaps."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or output.suffix.lower() not in {".cif", ".mmcif", ".pdbx"}:
        raise ValueError("prepared coordinates require a distinct mmCIF output path")
    if type(seed) is not int or not 0 < seed < 2**31:
        raise ValueError("repair seed must be a positive signed 32-bit integer")
    if assembly is not None or additive_policy != "preserve" or remove_components or keep_components:
        from ._prepared_assembly import select_assembly, filter_additives
    structure, selected = _read_model(source, model_number)
    model = selected.clone()
    for index in reversed(range(len(structure))):
        del structure[index]
    structure.add_model(model)
    diagnostics = []
    bond_orders = _recorded_orders(source)
    for name, order in _source_connections(structure, structure[0], diagnostics).items():
        bond_orders.setdefault(name, {1: "sing", 2: "doub", 3: "trip"}[order])
    original = {}
    for index, (chain, residue, atom) in enumerate(_records(structure[0]), start=1):
        if not all(isfinite(coordinate) for coordinate in _coordinates(atom)):
            raise ValueError(f"nonfinite coordinates for {_identity(chain, residue, atom)}")
        original[index] = {**_identity(chain, residue, atom), "model": model_number, "model_atom_index": index,
                           "serial": atom.serial, "position_angstrom": list(_coordinates(atom))}
        atom.serial = index
    if not original:
        raise ValueError("structure has no observed atoms")
    assembly_report = {"id": None, "selection": "asymmetric_unit"}
    removed = []
    if assembly is not None:
        assembly_report = select_assembly(structure, assembly, diagnostics, original, bond_orders)
    if additive_policy != "preserve" or remove_components or keep_components:
        removed = filter_additives(structure, additive_policy, remove_components, keep_components, diagnostics)
    breaks = _split_peptide_breaks(structure, diagnostics) if (repair_missing_atoms or cap_breaks) else []
    added = []
    if repair_missing_atoms:
        unknown = [{"chain": ch.name, "residue": str(res.seqid), "resname": res.name}
                   for ch in structure[0] for res in ch if _category(res) in ("modified_amino_acid", "ligand", "other_polymer")
                   and res.name not in REPAIRABLE_NCAA
                   and not gemmi.find_tabulated_residue(res.name).is_standard()]
        if unknown:
            diagnostics.append({"code": "untyped_components_preserved", "residues": unknown})
        diagnostics.extend(unobserved_ncaa(source, model_number, structure.raw_remarks))
        added.extend(_repair_modified_atoms(structure, source, ccd_path, diagnostics))
    if repair_missing_atoms or cap_breaks:
        added.extend(_repair_atoms(structure, repair_missing_atoms, cap_breaks, diagnostics, seed))
    mapped = [{"source": original[atom.serial], "prepared": {**_identity(chain, residue, atom),
                                                               "model_atom_index": i}}
              for i, (chain, residue, atom) in enumerate(_records(structure[0]), start=1) if atom.serial in original]
    if not mapped:
        raise ValueError("the selected preparation scope contains no observed atoms")
    if assembly is None and not removed:
        if len(mapped) != len(original):
            raise RuntimeError("repair lost or duplicated an observed source atom")
        for _, _, atom in _records(structure[0]):
            if atom.serial in original and list(_coordinates(atom)) != original[atom.serial]["position_angstrom"]:
                raise RuntimeError("repair changed a deposited Cartesian coordinate")
    structure.assign_serial_numbers()
    _write_coordinates(structure, output, bond_orders)
    return {
        "schema_version": 1, "source": str(source), "source_sha256": digest_file(source),
        "prepared": str(output), "prepared_sha256": digest_file(output),
        "source_model": model_number, "prepared_model_index": 1,
        "assembly": assembly_report, "removed_components": removed,
        "excluded_source_atom_indices": sorted(original.keys() - {row["source"]["model_atom_index"] for row in mapped}),
        "observed_atom_mapping": mapped, "added_atoms": added, "breaks": breaks,
        "caps": [row for row in added if row["reason"] == "native_free_termini"], "diagnostics": diagnostics,
    }


def remap_prepared_cluster(cluster: dict, preparation: dict) -> dict:
    """Translate observed source addresses through a one-to-one preparation map."""
    source_hash = cluster.get("source_sha256")
    prepared_model = preparation["prepared_model_index"]
    if source_hash == preparation["prepared_sha256"] and cluster.get("model", prepared_model) == prepared_model:
        return cluster
    source_model = preparation["source_model"]
    if (source_hash not in (None, preparation["source_sha256"])
            or cluster.get("model", source_model) != source_model):
        raise ValueError("cluster source structure or model differs from the input to structure preparation")

    indexed = defaultdict(list)
    named = defaultdict(list)
    fields = ("chain", "residue", "resname", "atom")
    for row in preparation["observed_atom_mapping"]:
        source = row["source"]
        indexed[source["model_atom_index"]].append(row)
        named[tuple(source[key] for key in fields)].append(row)

    atoms = []
    qm_to_source = []
    used = set()
    for index, atom in enumerate(cluster["atoms"]):
        reference = atom.get("source")
        prepared_index = None
        if reference:
            if "model_atom_index" in reference:
                rows = indexed.get(reference["model_atom_index"], ())
            else:
                rows = named.get(tuple(reference[key] for key in fields), ())
            matches = [row["prepared"] for row in rows if _same_atom_identity(row["source"], reference)]
            if len(matches) != 1:
                raise ValueError(
                    f"structure preparation mapped cluster source atom {index} to {len(matches)} observed atoms. "
                    "Build the cluster from the prepared structure when a source atom is removed or copied"
                )
            target, = matches
            prepared_index = target["model_atom_index"]
            if prepared_index in used:
                raise ValueError("prepared cluster atom mapping must be one-to-one")
            used.add(prepared_index)
            atom = {**atom, "source": {**target, "model": prepared_model}}
        atoms.append(atom)
        qm_to_source.append(prepared_index)

    if any(atom.get("source") is None and atom.get("role") != "cap" for atom in atoms):
        for group in preparation["assembly"].get("generators", ()):
            if any(any(op["translation_angstrom"]) or op["matrix"] != [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
                   for op in group["operators"]):
                raise ValueError("build the cluster from the prepared biological assembly to place generated atoms")

    return {
        **cluster, "atoms": atoms, "source": preparation["prepared"],
        "source_sha256": preparation["prepared_sha256"], "model": prepared_model,
        "atom_map": {
            "qm_to_source": qm_to_source,
            "source_to_qm": {str(source): index for index, source in enumerate(qm_to_source) if source is not None},
        },
    }
