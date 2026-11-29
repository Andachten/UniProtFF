"""Read deposition sequence slots and insert atoms without changing source rows."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile

import gemmi
import numpy as np

from ..storage import digest_file


BACKBONE = ("N", "CA", "C", "O")
_NON_HEAVY_ELEMENTS = {"H", "D", "X"}
AMINO = dict(zip(
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
    "ACDEFGHIKLMNPQRSTVWY", strict=True,
))


def rows(block, prefix):
    columns = block.get_mmcif_category(prefix, raw=True)
    if not columns:
        return
    keys = [key.lower() for key in columns]
    for values in zip(*columns.values(), strict=True):
        yield {key: gemmi.cif.as_string(value) for key, value in zip(keys, values, strict=True)}


@dataclass(frozen=True)
class Slot:
    chain: str
    entity: str
    label: int
    name: str
    author_chain: str
    number: str
    insertion: str

    @property
    def author_key(self):
        return self.author_chain, self.number, self.insertion

    def to_dict(self):
        return {
            "label_asym_id": self.chain, "label_seq_id": self.label, "resname": self.name,
            "chain": self.author_chain, "author_number": self.number, "insertion_code": self.insertion,
        }


@dataclass(frozen=True)
class Gap:
    chain: str
    start: int
    stop: int
    slots: tuple[Slot, ...]

    def report(self):
        return {"label_asym_id": self.chain, "first_label_seq_id": self.start + 1,
                "last_label_seq_id": self.stop, "length": self.stop - self.start}


class Deposition:
    """A selected experimental model with label-to-author numbering evidence."""

    def __init__(self, source: Path, model_number=1):
        self.source = Path(source).resolve(strict=True)
        if self.source.name.lower().removesuffix(".gz").rsplit(".", 1)[-1] not in {"cif", "mmcif", "pdbx"}:
            raise ValueError("internal gap repair requires deposited mmCIF sequence-to-coordinate mapping")
        self.document = gemmi.cif.read(str(self.source))
        self.block = self.document.sole_block()
        column = self.block.find_loop("_atom_site.id")
        if not column:
            raise ValueError("mmCIF contains no looped _atom_site records")
        self.atom_loop = column.get_loop()
        self.tags = {tag[11:].lower(): i for i, tag in enumerate(self.atom_loop.tags)}
        required = {"id", "label_asym_id", "label_seq_id", "label_comp_id", "label_atom_id",
                    "auth_asym_id", "auth_seq_id", "cartn_x", "cartn_y", "cartn_z", "type_symbol"}
        if required - self.tags.keys():
            raise ValueError("incomplete mmCIF atom identity columns: " + ", ".join(sorted(required - self.tags.keys())))
        self.original = self._atom_rows(self.atom_loop)
        self.ids = {self.get(row, "id") for row in self.original}
        if len(self.ids) != len(self.original):
            raise ValueError("mmCIF atom identifiers are not unique")
        models = tuple(dict.fromkeys(self.get(row, "pdbx_pdb_model_num") or "1" for row in self.original))
        if type(model_number) is not int or not 1 <= model_number <= len(models):
            raise ValueError(f"model must select one of the {len(models)} deposited models")
        self.model = models[model_number - 1]
        self.groups = defaultdict(list)
        self.selected_indices = []
        for index, row in enumerate(self.original):
            if (self.get(row, "pdbx_pdb_model_num") or "1") != self.model:
                continue
            self.selected_indices.append(index)
            label = self.get(row, "label_seq_id")
            if label.isdigit():
                self.groups[(self.get(row, "label_asym_id"), int(label))].append((index, row))
        self.chains = self._chain_slots()

    @staticmethod
    def _atom_rows(loop):
        width = len(loop.tags)
        values = loop.values
        return [tuple(values[i:i + width]) for i in range(0, len(values), width)]

    def get(self, row, tag):
        return gemmi.cif.as_string(row[self.tags[tag]]) if tag in self.tags else ""

    def xyz(self, row):
        return np.array([gemmi.cif.as_number(row[self.tags[f"cartn_{axis}"]]) for axis in "xyz"])

    def occupancy(self, row):
        if not self.get(row, "occupancy"):
            return 1.0
        return gemmi.cif.as_number(row[self.tags["occupancy"]])

    def _observed_xyz(self, row):
        if self.occupancy(row) > 0:
            xyz = self.xyz(row)
            if np.isfinite(xyz).all():
                return xyz
        return None

    def author_key(self, row):
        return tuple(self.get(row, key) for key in ("auth_asym_id", "auth_seq_id", "pdbx_pdb_ins_code"))

    def _chain_slots(self):
        proteins = {row["entity_id"] for row in rows(self.block, "_entity_poly.")
                    if row.get("type", "").lower() == "polypeptide(l)"}
        seen = defaultdict(list)
        unobserved = {}
        for row in rows(self.block, "_pdbx_unobs_or_zero_occ_residues."):
            if (row.get("pdb_model_num") or "1") != self.model or not row.get("label_seq_id", "").isdigit():
                continue
            key = row.get("label_asym_id"), int(row["label_seq_id"])
            unobserved[key] = (row.get("auth_asym_id", ""), row.get("auth_seq_id", ""),
                               row.get("pdb_ins_code", ""))
        for row in rows(self.block, "_pdbx_poly_seq_scheme."):
            if row.get("entity_id") in proteins and row.get("seq_id", "").isdigit():
                seen[row["asym_id"]].append(row)
        if not seen:
            raise ValueError("mmCIF has no _pdbx_poly_seq_scheme for a deposited L-protein chain")
        chains = {}
        for chain, table in seen.items():
            seq = defaultdict(list)
            for row in table:
                seq[int(row["seq_id"])].append(row)
            slots = []
            for position in range(1, max(seq) + 1):
                options = seq.get(position, [])
                if len(options) != 1:
                    slots.append(None)
                    continue
                row, = options
                present = self.groups.get((chain, position))
                key = unobserved.get((chain, position), ("", "", ""))
                if present:
                    key = self.author_key(present[0][1])
                author_chain = key[0] or row.get("pdb_strand_id", "")
                number = key[1] or row.get("pdb_seq_num", "") or row.get("auth_seq_num", "")
                insertion = key[2] or row.get("pdb_ins_code", "")
                slots.append(Slot(chain, row["entity_id"], position, row["mon_id"], author_chain, number, insertion))
            chains[chain] = tuple(slots)
        return chains

    def sequence(self, chain):
        return "".join(AMINO.get(slot.name, "X") if slot else "X" for slot in self.chains[chain])

    def backbone(self, chain):
        output = np.full((len(self.chains[chain]), len(BACKBONE), 3), np.nan, dtype=np.float32)
        for index, _ in enumerate(output):
            candidates = defaultdict(list)
            for _, row in self.groups.get((chain, index + 1), ()):
                name = self.get(row, "label_atom_id")
                if name in BACKBONE and (xyz := self._observed_xyz(row)) is not None:
                    candidates[name].append((self.get(row, "label_alt_id"), self.occupancy(row), xyz))
            if len(candidates) != len(BACKBONE):
                continue
            conformers = {alt for values in candidates.values() for alt, _, _ in values}
            best = None
            for alt in sorted(conformers):
                picked = []
                for name in BACKBONE:
                    matches = [candidate for candidate in candidates[name] if candidate[0] in {"", alt}]
                    if matches:
                        picked.append(max(matches, key=lambda candidate: candidate[1]))
                if len(picked) == len(BACKBONE):
                    score = sum(candidate[1] for candidate in picked)
                    if best is None or score > best[0]:
                        best = score, [candidate[2] for candidate in picked]
            if best is not None:
                output[index] = best[1]
        return output

    def link_endpoints(self):
        label, author = set(), set()
        for row in rows(self.block, "_struct_conn."):
            if not row.get("conn_type_id", "").lower().startswith(("covale", "disulf", "metalc")):
                continue
            for i in (1, 2):
                prefix = f"ptnr{i}_"
                number = row.get(prefix + "label_seq_id", "")
                if number.isdigit():
                    label.add((row.get(prefix + "label_asym_id"), int(number)))
                auth = row.get(prefix + "auth_seq_id", "")
                if auth:
                    insertion = row.get(f"pdbx_ptnr{i}_pdb_ins_code", "")
                    author.add((row.get(prefix + "auth_asym_id"), auth, insertion))
        return label, author

    def gaps(self, max_length, chain_filter=None):
        linked, linked_author = self.link_endpoints()
        existing_authors = {self.author_key(self.original[i]) for i in self.selected_indices}
        detected, skipped = [], []
        for chain, sequence in self.chains.items():
            if chain_filter and chain_filter != chain and chain_filter not in {
                slot.author_chain for slot in sequence if slot
            }:
                continue
            observed_sites = [
                any(self.get(row, "type_symbol").upper() not in _NON_HEAVY_ELEMENTS
                    and self._observed_xyz(row) is not None
                    for _, row in self.groups.get((chain, index + 1), ()))
                for index in range(len(sequence))
            ]
            if not any(observed_sites):
                whole_chain = Gap(chain, 0, len(sequence), sequence)
                skipped.append({**whole_chain.report(), "reason": "entire_chain_unobserved"})
                continue
            backbone = self.backbone(chain)
            for observed, indices in groupby(range(len(sequence)), key=observed_sites.__getitem__):
                if observed:
                    continue
                run = list(indices)
                start, stop = run[0], run[-1] + 1
                gap = Gap(chain, start, stop, sequence[start:stop])
                if start == 0 or stop == len(sequence):
                    skipped.append({**gap.report(), "reason": "terminus"})
                    continue
                placeholders = {
                    label: self.groups[(chain, label)]
                    for label in range(start + 1, stop + 1) if (chain, label) in self.groups
                }
                if placeholders:
                    zero_occupancy = [label for label, records in placeholders.items()
                                      if all(self.occupancy(row) == 0 for _, row in records)]
                    reason = ("zero_occupancy_atom_records" if len(zero_occupancy) == len(placeholders)
                              else "unobserved_atom_site_records")
                    skipped.append({**gap.report(), "reason": reason,
                                    "deposited_atom_site_labels": list(placeholders),
                                    "zero_occupancy_labels": zero_occupancy})
                    continue
                reason = None
                if stop - start > max_length:
                    reason = "outside_checkpoint_length_range"
                elif any(slot is None or slot.name not in AMINO or not slot.author_chain
                         or not slot.number.lstrip("-").isdigit() for slot in gap.slots):
                    reason = "ambiguous_deposition_sequence_or_author_number"
                elif len({slot.author_key for slot in gap.slots}) != len(gap.slots) or any(
                    slot.author_key in existing_authors for slot in gap.slots
                ):
                    reason = "author_residue_identifier_collision"
                elif any((chain, slot.label) in linked or slot.author_key in linked_author for slot in gap.slots):
                    reason = "unobserved_deposited_link_endpoint"
                elif not np.isfinite(backbone[[start - 1, stop]]).all():
                    reason = "incomplete_flanking_backbone"
                elif np.linalg.norm(backbone[start - 1, 1] - backbone[stop, 1]) > 4.25 * (stop - start + 1):
                    reason = "flanking_sites_outside_peptide_reach"
                if reason:
                    skipped.append({**gap.report(), "reason": reason})
                else:
                    detected.append(gap)
        return detected, skipped

    def heavy_environment(self):
        points, records = [], []
        for index in self.selected_indices:
            row = self.original[index]
            if self.get(row, "type_symbol").upper() in _NON_HEAVY_ELEMENTS or \
                    self.get(row, "label_comp_id") in {"HOH", "WAT", "DOD"}:
                continue
            if (xyz := self._observed_xyz(row)) is not None:
                points.append(xyz)
                records.append((self.get(row, "label_asym_id"), self.get(row, "label_seq_id"),
                                self.get(row, "label_atom_id"), self.get(row, "type_symbol")))
        return np.asarray(points, dtype=np.float32), records

    def append_gaps(self, output, replacements):
        """Insert only modeled residues and verify all old atom records in the persisted output."""
        output = Path(output).resolve()
        if output == self.source or output.suffix.lower() not in {".cif", ".mmcif", ".pdbx"}:
            raise ValueError("choose a distinct mmCIF output file")
        next_id = max((int(value) for value in self.ids if value.isdigit()), default=0)
        inserted = set()
        additions = []
        for gap, residues in replacements:
            insert_before = min(index for index, _ in self.groups[(gap.chain, gap.stop + 1)])
            new_rows = []
            for slot, atoms in zip(gap.slots, residues, strict=True):
                for name, element, point in atoms:
                    next_id += 1
                    atom_id = str(next_id)
                    row = ["?"] * len(self.tags)
                    values = {
                        "group_pdb": "ATOM", "id": atom_id, "type_symbol": element, "label_atom_id": name,
                        "label_alt_id": ".", "label_comp_id": slot.name, "label_asym_id": slot.chain,
                        "label_entity_id": slot.entity, "label_seq_id": str(slot.label),
                        "pdbx_pdb_ins_code": slot.insertion or "?", "auth_atom_id": name,
                        "auth_comp_id": slot.name, "auth_asym_id": slot.author_chain, "auth_seq_id": slot.number,
                        "pdbx_pdb_model_num": self.model, "occupancy": "1.00", "b_iso_or_equiv": "?",
                    }
                    if not np.isfinite(point).all():
                        raise ValueError("a modeled atom has nonfinite coordinates")
                    values.update({f"cartn_{axis}": f"{component:.6f}" for axis, component in zip("xyz", point, strict=True)})
                    for tag, word in values.items():
                        if tag in self.tags:
                            row[self.tags[tag]] = gemmi.cif.quote(word) if word not in {".", "?"} else word
                    new_rows.append(row)
                    inserted.add(atom_id)
            additions.append((insert_before, new_rows))
        for insert_before, atoms in sorted(additions, reverse=True):
            for row in reversed(atoms):
                self.atom_loop.add_row(row, insert_before)
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output.parent, suffix=".cif", delete=False) as temp:
            staged = Path(temp.name)
        try:
            self.document.write_file(str(staged))
            check = gemmi.cif.read(str(staged)).sole_block().find_loop("_atom_site.id").get_loop()
            actual = self._atom_rows(check)
            old = [row for row in actual if self.get(row, "id") not in inserted]
            if old != self.original or len(actual) - len(old) != len(inserted):
                raise RuntimeError("persisted gap repair changed deposited atom records")
            staged.replace(output)
        finally:
            staged.unlink(missing_ok=True)
        selected_rows = [row for row in actual if (self.get(row, "pdbx_pdb_model_num") or "1") == self.model]
        mapping = {self.get(row, "id"): index for index, row in enumerate(selected_rows, start=1)}
        original_indices = [mapping[self.get(self.original[i], "id")] for i in self.selected_indices]
        return {"prepared": str(output), "prepared_sha256": digest_file(output),
                "observed_rows_preserved": len(self.original), "max_observed_displacement_angstrom": 0.0,
                "added_atoms": len(inserted), "selected_source_to_output_index": original_indices}
