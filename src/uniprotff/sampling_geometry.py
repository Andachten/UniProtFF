"""Extract physically defined observables from periodic XTC and DCD samples."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import mdtraj as md
import numpy as np

from .sampling_precision import summarize_series
from .storage import artifact_digests, digest_file, fingerprint, read_json, write_json

_WATER = {"HOH", "SOL", "WAT", "OPC", "TIP3", "TIP3P", "TIP4", "TIP4P"}
_DONOR_ELEMENTS = {7, 8, 9, 15, 16, 17, 34, 35, 52, 53}
_BACKBONE_REGIONS = {
    "alpha_right": {"phi_degrees": [[-100, -30]], "psi_degrees": [[-90, 0]]},
    "extended": {"phi_degrees": [[-180, -60]], "psi_degrees": [[-180, -150], [90, 180]]},
}


def _topology(mapping: dict) -> tuple[md.Topology, set[tuple[int, int]]]:
    atoms, residues = mapping["atoms"], mapping["residues"]
    if mapping.get("atom_index_base") != 0 or not atoms or [atom["index"] for atom in atoms] != list(range(len(atoms))):
        raise ValueError("sampling requires the exported contiguous, zero-based atom map")
    if [row["index"] for row in residues] != list(range(len(residues))):
        raise ValueError("sampling requires contiguous exported residue indices")
    topology = md.Topology()
    previous_chain = None
    chain = None
    md_residues = []
    for row in residues:
        if chain is None or row["chain"] != previous_chain:
            previous_chain = row["chain"]
            chain = topology.add_chain(chain_id=str(previous_chain))
        md_residues.append(topology.add_residue(row["name"], chain, resSeq=row["number"]))
    for index, atom in enumerate(atoms):
        number = atom["atomic_number"]
        element = md.element.Element.getByAtomicNumber(number) if number else md.element.virtual_site
        md_atom = topology.add_atom(atom["name"], element, md_residues[atom["residue"]])
        if md_atom.index != index:
            raise ValueError("MDTraj reordered the verified topology atom map")
    bonds = {tuple(sorted(row["atoms"])) for row in mapping["bonds"]}
    for first, second in sorted(bonds):
        if not 0 <= first < second < len(atoms):
            raise ValueError("exported covalent geometry contains an invalid bond")
        topology.add_bond(topology.atom(first), topology.atom(second))
    return topology, bonds


def _backbone(mapping: dict, bonds: set[tuple[int, int]]) -> list[tuple]:
    atoms = mapping["atoms"]
    backbone = {}
    for residue in mapping["residues"]:
        named = [(atoms[index]["name"], index) for index in residue["atoms"] if atoms[index]["name"] in {"N", "CA", "C"}]
        if len(named) != 3 or len(dict(named)) != 3:
            continue
        names = dict(named)
        n, ca, c = (names[name] for name in ("N", "CA", "C"))
        if [atoms[i]["atomic_number"] for i in (n, ca, c)] != [7, 6, 6]:
            continue
        if all(tuple(sorted(edge)) in bonds for edge in ((n, ca), (ca, c))):
            backbone[residue["index"]] = (n, ca, c)
    carbonyls = {c for _, _, c in backbone.values()}
    nitrogens = {n for n, _, _ in backbone.values()}
    preceding, following = defaultdict(list), defaultdict(list)
    for first, second in bonds:
        c, n = (first, second) if first in carbonyls else (second, first)
        if c in carbonyls and n in nitrogens and atoms[c]["residue"] != atoms[n]["residue"]:
            preceding[n].append(c)
            following[c].append(n)
    return [(index, [preceding[n][0], n, ca, c], [n, ca, c, following[c][0]])
            for index, (n, ca, c) in backbone.items() if len(preceding[n]) == len(following[c]) == 1]


def _metals(mapping: dict, cutoffs: dict, bonds: set[tuple[int, int]]) -> tuple[dict, list]:
    atoms = mapping["atoms"]
    donors = {atom["index"] for atom in atoms if atom["atomic_number"] in _DONOR_ELEMENTS}
    sites, excluded = {}, []
    contacts = bonds | {tuple(sorted(pair)) for pair in mapping.get("coordination_pairs", [])}
    for site in mapping.get("provenance", {}).get("metal_sites", []):
        center = site["atom_index"]
        if type(center) is not int or not 0 <= center < len(atoms):
            raise ValueError("metal index is outside the verified atom map")
        element = site.get("element") or md.element.Element.getByAtomicNumber(atoms[center]["atomic_number"]).symbol
        charge = site.get("formal_charge_e")
        if charge is None and site.get("model") in {"12-6-4", "nonbonded"}:
            charge = site.get("charge_e", atoms[center].get("charge_e"))
        cutoff = cutoffs.get(f"{element}{abs(charge):g}{'+' if charge > 0 else '-'}") if charge else None
        if cutoff is None:
            cutoff = cutoffs.get(element)
        basis = "sampling.toml"
        if cutoff is None and site.get("first_shell_cutoff_nm") is not None:
            cutoff, basis = site["first_shell_cutoff_nm"], "metal site record"
        if cutoff is None and element == "Mg" and charge == 2:
            cutoff, basis = 0.30, "project Mg2+ distance criterion"
        if cutoff is None:
            excluded.append({"atom_index": center, "element": element, "reason": "no defined first-shell distance cutoff"})
            continue
        if not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError(f"invalid first-shell distance cutoff for metal atom {center}")
        declared = {second if first == center else first for first, second in contacts if center in (first, second)}
        sites[center] = (element, float(cutoff), basis, sorted((donors | declared) - {center}))
    return sites, excluded


def _trajectory_chunks(directory: Path, request: dict, topology: md.Topology, chunk: int):
    files = request["trajectories"]
    if request["identity"]["engine"] == "GROMACS":
        for frames in md.iterload(str(directory / "prod.xtc"), top=topology, chunk=chunk):
            yield frames, frames.time
        return
    samples = sorted(Path(name) for name in files if Path(name).name == "sampling.json")
    covered = set(samples)
    for sample in samples:
        expected = np.asarray([row["time_ps"] for row in read_json(directory / sample)["frames"]], dtype=float)
        current = sample.parent / "trajectory.dcd"
        last = sample.parent / "last-frame.dcd"
        parts = (current, last) if last.as_posix() in files else (current,)
        offset = 0
        for part in parts:
            if part.as_posix() not in files:
                raise ValueError(f"production segment lacks a verified DCD file: {part}")
            covered.add(part)
            total = 0
            target = len(expected) - 1 if len(parts) == 2 and part == current else len(expected)
            for frames in md.iterload(str(directory / part), top=topology, chunk=chunk):
                count = len(frames)
                if offset + count > target:
                    raise ValueError(f"decoded DCD has excess frames: {part}")
                yield frames, expected[offset:offset + count]
                offset += count
                total += count
            if not total or offset != target:
                raise ValueError(f"decoded DCD frame count differs from verified sampling: {part}")
    if {file.as_posix() for file in covered} != set(files):
        raise ValueError("OpenMM DCDs do not have a bijective relationship to sampling manifests")


def _regular_schedule(times: np.ndarray) -> tuple[float | None, bool]:
    steps = np.diff(times)
    if not np.isfinite(times).all() or np.any(steps <= 0):
        raise ValueError("decoded trajectory time is nonfinite or nonmonotonic")
    if not len(steps):
        return None, False
    stride = float(np.median(steps))
    tolerance = max(1e-3, 4 * np.finfo(np.float32).eps * float(np.max(np.abs(times))))
    if np.allclose(steps, stride, rtol=0, atol=tolerance):
        return stride, False
    if len(steps) > 1 and steps[-1] < steps[0] - tolerance and np.allclose(steps[:-1], steps[0], rtol=0, atol=tolerance):
        return float(steps[0]), True
    return None, False


def _range_mask(values: np.ndarray, ranges: list) -> np.ndarray:
    return np.logical_or.reduce([(values >= low) & (values < high) for low, high in ranges])


def _site_label(mapping: dict, index: int) -> dict:
    row = mapping["residues"][index]
    return {name: row.get(name) for name in ("index", "chain", "number", "insertion_code", "name")}


def _atom_label(mapping: dict, index: int) -> dict:
    row = mapping["atoms"][index]
    label = {"index": index, "name": row["name"], "residue": _site_label(mapping, row["residue"])}
    if source := row.get("source"):
        label["source"] = {name: source.get(name) for name in ("chain", "residue", "resname", "atom", "model", "altloc")}
    return label


def collect_observables(request: dict) -> dict:
    directory = Path(request["directory"])
    map_path = Path(request["mapping"])
    expected = request["trajectories"]
    if digest_file(map_path) != request["mapping_sha256"]:
        raise ValueError("topology atom map changed after production verification")
    mapping = read_json(map_path)
    topology, bonds = _topology(mapping)
    backbone = _backbone(mapping, bonds)
    quartets = [torsion for _, phi, psi in backbone for torsion in (phi, psi)]
    policy = request["identity"]["policy"]
    metals, excluded = _metals(mapping, policy["metal_cutoffs_nm"], bonds)
    solute = np.array([atom.index for atom in topology.atoms
                       if not atom.residue.is_water and atom.residue.name not in _WATER], dtype=int)
    no_atoms = sum(topology.atom(int(index)).element.atomic_number in {7, 8} for index in solute)
    chunk = max(1, min(32, 4_000_000 // max(topology.n_atoms, no_atoms ** 2)))
    times, angles, shells, hydrogen_bonds = [], [], defaultdict(list), defaultdict(list)
    offset = 0
    maximum_radius = max((entry[1] for entry in metals.values()), default=0)
    for frames, time in _trajectory_chunks(directory, request, topology, chunk):
        if frames.n_atoms != topology.n_atoms or not np.isfinite(frames.xyz).all() or frames.unitcell_vectors is None:
            raise ValueError("trajectory frames differ from the exported periodic topology")
        vectors = frames.unitcell_vectors
        volumes = np.abs(np.linalg.det(vectors))
        if not np.isfinite(vectors).all() or np.any(volumes <= 1e-8):
            raise ValueError("trajectory has a missing or invalid periodic unit cell")
        if maximum_radius:
            faces = np.linalg.norm(np.cross(vectors[:, (1, 2, 0)], vectors[:, (2, 0, 1)]), axis=-1)
            if maximum_radius >= 0.5 * np.min(volumes[:, None] / faces):
                raise ValueError("first-shell cutoff exceeds half the minimum periodic face height")
        times.extend(time)
        if quartets:
            angles.append(np.rad2deg(md.compute_dihedrals(frames, quartets, periodic=True)))
        if no_atoms >= 2:
            subset = frames.atom_slice(solute)
            for frame_index, rows in enumerate(md.wernet_nilsson(subset, periodic=True, exclude_water=True)):
                pairs = {(int(solute[row[0]]), int(solute[row[2]])) for row in rows}
                for pair in pairs:
                    hydrogen_bonds[pair].append(offset + frame_index)
        for center, (_, radius, _, donors) in metals.items():
            neighbors = md.compute_neighbors(frames, radius, [center], haystack_indices=donors, periodic=True)
            shells[center].extend(map(len, neighbors))
        offset += len(frames)
    if offset != request["frames"] or not offset:
        raise ValueError("decoded frame count differs from verified production sampling")
    if digest_file(map_path) != request["mapping_sha256"] or artifact_digests(directory, expected) != expected:
        raise ValueError("sampling input artifacts changed after production verification")
    stride, terminal = _regular_schedule(np.asarray(times))
    used = offset - int(terminal)
    targets = policy["precision"]
    metrics = []

    def add(info: dict, values, mode: str):
        occupancy = mode == "occupancy"
        stats = summarize_series(values[:used], stride, targets[mode], occupancy=occupancy)
        metrics.append({**info, "unit": "fraction" if occupancy else "count", **stats})

    if angles:
        all_angles = np.concatenate(angles)
        for index, (residue, _, psi_atoms) in enumerate(backbone):
            phi, psi = all_angles[:, 2 * index:2 * index + 2].T
            for name, region in _BACKBONE_REGIONS.items():
                selection = _range_mask(phi, region["phi_degrees"]) & _range_mask(psi, region["psi_degrees"])
                add({"id": f"backbone:{residue}:{name}", "kind": "backbone_region_occupancy",
                     "residue": _site_label(mapping, residue), "alpha_carbon": _atom_label(mapping, psi_atoms[1]),
                     "region": name}, selection, "occupancy")
    for (donor, acceptor), hits in sorted(hydrogen_bonds.items()):
        occupancy = np.zeros(offset, dtype=bool)
        occupancy[hits] = True
        add({"id": f"hbond:{donor}:{acceptor}", "kind": "hydrogen_bond_occupancy",
             "donor": _atom_label(mapping, donor), "acceptor": _atom_label(mapping, acceptor)}, occupancy, "occupancy")
    for center, (element, radius, basis, _) in metals.items():
        add({"id": f"metal:{center}", "kind": "first_shell_coordination_number", "metal": _atom_label(mapping, center),
             "element": element, "cutoff_nm": radius, "cutoff_basis": basis}, shells[center], "coordination_count")
    decoded = {name: value for name, value in expected.items() if Path(name).suffix in {".xtc", ".dcd"}}
    return {
        "schema_version": 1, "input_sha256": request["input_sha256"],
        "system_fingerprint": fingerprint(request["identity"]), "engine": request["identity"]["engine"],
        "forcefield": mapping.get("forcefield"), "water_model": mapping.get("water_model"),
        "seed": request["seed"], "coordinate_sha256": fingerprint(decoded),
        "topology_sha256": request["mapping_sha256"], "trajectory_sha256": expected, "mdtraj": md.__version__,
        "frames_decoded": offset, "frames_used": used, "frame_stride_ps": stride,
        "short_terminal_frame_omitted": terminal, "policy": policy,
        "definitions": {
            "backbone_regions": _BACKBONE_REGIONS,
            "hydrogen_bonds": "periodic Wernet–Nilsson geometric N/O screen, solvent excluded; one occupancy per donor–acceptor pair",
            "coordination": "periodic minimum-image distance to configured donor elements and explicitly connected atoms",
            "statistics": "initial monotone positive autocorrelation pairs and 95% Student t intervals on complete blocks",
        },
        "metal_sites_without_cutoff": excluded, "observables": metrics,
    }


if __name__ == "__main__":
    write_json(Path(sys.argv[1]), collect_observables(json.load(sys.stdin)))
