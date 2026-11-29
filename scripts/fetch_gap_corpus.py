"""Cache sequence-diverse experimental protein entries for gap-flow training."""

from __future__ import annotations

import argparse
import gzip
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import gemmi

from uniprotff.storage import write_json


SOURCE_TAXA = (9606, 4932, 559292, 3702)
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
FILES = "https://files.rcsb.org/download/"
TITLE_EXCLUSIONS = ("virus", "viral", "capsid", "virulence", "toxin", "pathogenic", "phage", "infectivity")


def fetch(url: str, timeout: int) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "UniProtFF gap-flow research corpus"})
    for i in range(2):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as stream:
                return stream.read()
        except OSError:
            if i:
                raise
    raise RuntimeError("unreachable fetch state")


def term(attribute, operator, value):
    return {"type": "terminal", "service": "text",
            "parameters": {"attribute": attribute, "operator": operator, "value": value}}


def representatives(limit, start):
    query = {
        "query": {"type": "group", "logical_operator": "and", "nodes": [
            term("rcsb_entity_source_organism.taxonomy_lineage.id", "in", [str(taxon) for taxon in SOURCE_TAXA]),
            term("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
            term("rcsb_entry_info.resolution_combined", "less_or_equal", 2.15),
            term("entity_poly.rcsb_sample_sequence_length", "range",
                 {"from": 55, "to": 320, "include_lower": True, "include_upper": True}),
        ]},
        "return_type": "polymer_entity",
        "request_options": {
            "paginate": {"start": start, "rows": limit},
            "group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": 30},
            "group_by_return_type": "representatives",
        },
    }
    url = SEARCH + "?json=" + urllib.parse.quote(json.dumps(query, separators=(",", ":")))
    data = json.loads(fetch(url, 28))
    identifiers = [row["identifier"] for row in data["result_set"]]
    return identifiers, query


def approved_protein_entry(block, entity):
    title = gemmi.cif.as_string(block.find_value("_struct.title") or "")
    if any(term in title.lower() for term in TITLE_EXCLUSIONS):
        return False
    polymer = list(block.find("_entity_poly.", ["entity_id", "type"]))
    proteins = {r[0] for r in polymer if "polypeptide(l)" in gemmi.cif.as_string(r[1]).lower()}
    if entity not in proteins or len(proteins) != len(polymer):
        return False
    taxa = {}
    for prefix, field in (("_entity_src_gen.", "pdbx_gene_src_ncbi_taxonomy_id"),
                          ("_entity_src_nat.", "pdbx_ncbi_taxonomy_id")):
        for row in block.find(prefix, ["entity_id", field]):
            if row[1].isdigit():
                taxa.setdefault(row[0], set()).add(int(row[1]))
    return all(taxa.get(key) and taxa[key] <= set(SOURCE_TAXA) for key in proteins)


def get_entry(root, identifier):
    pdb, entity = identifier.split("_", maxsplit=1)
    target = root / (pdb + ".cif.gz")
    try:
        packed = target.read_bytes() if target.is_file() else fetch(FILES + target.name, 20)
        block = gemmi.cif.read_string(gzip.decompress(packed).decode()).sole_block()
        if block.name.upper() != pdb or not approved_protein_entry(block, entity):
            return identifier, None, "source_filter"
        if not target.is_file():
            with NamedTemporaryFile(dir=root, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    stream.write(packed)
                    stream.close()
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)
        return identifier, target.name, "cached"
    except (OSError, ValueError, RuntimeError) as error:
        return identifier, None, type(error).__name__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--limit", type=int, default=480)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    ids, query = representatives(args.limit, args.start)
    print(f"Selected {len(ids)} RCSB representatives before entry checks", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        rows = []
        for identifier, p, state in workers.map(lambda code: get_entry(args.folder, code), ids):
            rows.append({"identifier": identifier, "file": p, "status": state})
    manifest = {
        "schema_version": 1, "request": query, "source": SEARCH,
        "approved_source_taxa": list(SOURCE_TAXA), "entries": rows,
    }
    write_json(args.folder / f"manifest-{args.start}.json", manifest)
    passed = sum(row["file"] is not None for row in rows)
    print(f"Cached {passed} approved, sequence-diverse polymer entities", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
