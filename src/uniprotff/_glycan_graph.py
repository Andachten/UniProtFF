"""Use deposited branch numbering to recover explicit carbohydrate links."""

from collections import defaultdict
from pathlib import Path

import gemmi

from ._sulfated_glycans import GAG_SUGARS


_BRANCH_CONNECTION = "uniprotff-glycan-branch-"


def connection_source(structure: gemmi.Structure, record: gemmi.Connection) -> str:
    if record.name.startswith(_BRANCH_CONNECTION):
        return "_pdbx_entity_branch_link"
    return "LINK/SSBOND" if structure.input_format == gemmi.CoorFormat.Pdb else "_struct_conn"


def is_sugar(name: str) -> bool:
    return name in GAG_SUGARS or gemmi.find_tabulated_residue(name).kind == gemmi.ResidueKind.PYR


def _key(address: gemmi.AtomAddress) -> tuple:
    return address.chain_name, str(address.res_id.seqid), address.res_id.name, address.atom_name


def add_branch_connections(path: Path, structure: gemmi.Structure, model: gemmi.Model) -> None:
    if structure.input_format != gemmi.CoorFormat.Mmcif:
        return
    block = gemmi.cif.read(str(path)).sole_block()
    links = block.find("_pdbx_entity_branch_link.", [
        "link_id", "entity_id", "entity_branch_list_num_1", "comp_id_1", "atom_id_1",
        "entity_branch_list_num_2", "comp_id_2", "atom_id_2",
    ])
    if not links:
        return
    sites = defaultdict(list)
    for chain in model:
        for residue in chain:
            sites[residue.subchain, residue.name].append((chain.name, residue))
    by_entity = defaultdict(set)
    members = {}
    for row in block.find("_pdbx_branch_scheme.", [
        "asym_id", "entity_id", "mon_id", "num", "?pdb_asym_id", "?pdb_seq_num",
    ]):
        asym, entity, comp, number = (row.str(i) for i in range(4))
        chain_id, pdb_number = ((row.str(i) or None) if row.has(i) else None for i in (4, 5))
        matches = [
            (chain, residue) for chain, residue in sites[asym, comp]
            if (chain_id is None or chain_id == chain)
            and (str(residue.seqid.num) == pdb_number if pdb_number is not None else str(residue.label_seq) == number)
        ]
        by_entity[entity].add(asym)
        if not matches:
            continue
        key = asym, number, comp
        if len(matches) != 1 or key in members:
            raise ValueError(f"ambiguous mmCIF glycan branch residue {asym}:{number}:{comp}")
        members[key] = matches[0]

    present = {
        frozenset((_key(record.partner1), _key(record.partner2)))
        for record in structure.connections
        if record.type == gemmi.ConnectionType.Covale and record.asu != gemmi.Asu.Different
    }
    for row in links:
        link_id, entity, first_num, first_comp, first_atom, second_num, second_comp, second_atom = (
            row.str(i) for i in range(len(row))
        )
        for asym in sorted(by_entity[entity]):
            first = members.get((asym, first_num, first_comp))
            second = members.get((asym, second_num, second_comp))
            if first is None or second is None:
                continue
            addresses = [
                gemmi.AtomAddress(chain, residue.seqid, residue.name, atom)
                for (chain, residue), atom in ((first, first_atom), (second, second_atom))
            ]
            key = frozenset(map(_key, addresses))
            if key in present:
                continue
            record = gemmi.Connection()
            record.name = f"{_BRANCH_CONNECTION}{asym}-{link_id}"
            record.type = gemmi.ConnectionType.Covale
            record.asu = gemmi.Asu.Same
            record.partner1, record.partner2 = addresses
            structure.connections.append(record)
            present.add(key)
