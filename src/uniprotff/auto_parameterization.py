"""Resolve missing ligand templates from the project catalog or native tools."""

from __future__ import annotations

import gzip
import os
import re
import subprocess
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import parmed
from parmed.modeller import ResidueTemplate
from parmed.openmm import OpenMMParameterSet
from parmed.parameters import ParameterSet
from rdkit import Chem

from .external_tools import tool_path
from .workspace import project_root
from .chemistry import analyze_structure
from .cluster import build_cluster
from .components import ComponentLibrary
from .fitting.electrostatics import fit_charges
from .orca import resolve_orca
from .parameters import catalog_path, find_parameters
from .qm_workflow import QmWorkflowOptions, run_qm_workflow
from .storage import artifact_lock, artifact_digests, digest_file, fingerprint, read_json, write_json

_UNKNOWN_TEMPLATE = (
    re.compile(r"No template found for chainid <(?P<chain>.*?)> resid <(?P<id>.*?)> resname <(?P<name>.*?)>"),
    re.compile(r"No template found for residue \d+ \((?P<name>[^)]+)\)"),
)
_ORGANIC_ELEMENTS = frozenset({"H", "C", "N", "O", "F", "P", "S", "Cl", "Br"})
_AMBER_TOOLS = ("antechamber", "parmchk2", "tleap")
_FORMAL_BONDS = {1.0: Chem.BondType.SINGLE, 1.5: Chem.BondType.AROMATIC,
                 2.0: Chem.BondType.DOUBLE, 3.0: Chem.BondType.TRIPLE}


def missing_template(message: str) -> dict[str, str] | None:
    for pattern in _UNKNOWN_TEMPLATE:
        if found := pattern.match(message):
            return found.groupdict()
    return None


def _identity(row: dict) -> tuple[str, str, str]:
    return row["chain"], row["residue"], row["resname"]


def _assert_isolated(rows: list[dict], analysis: dict) -> None:
    components = {_identity(row) for row in rows}
    for key in ("connections", "candidate_connections"):
        for edge in analysis.get(key, ()):
            endpoints = {_identity(atom) for atom in edge["atoms"]}
            if len(endpoints) > 1 and endpoints & components:
                raise ValueError("automatic ligand typing requires evidence for the cross-residue link: "
                                 + ", ".join(":".join(site) for site in sorted(endpoints)))


def _cached_ccd(source: Path, name: str, ccd: Path | None) -> Path | None:
    definition = ComponentLibrary(source, ccd).lookup(name)
    if ccd is not None or (definition and definition.atoms) or not re.fullmatch(r"[A-Z0-9]{1,5}", name):
        return ccd
    root = project_root() / "downloads"
    archive = root / "wwpdb" / "components.cif.gz"
    if not archive.is_file():
        return None
    cache = root / "ccd"
    cache.mkdir(exist_ok=True)
    target = cache / f"{name}.cif"
    marker = f"data_{name}".encode("ascii")
    selected = []
    with gzip.open(archive, "rb") as stream:
        for line in stream:
            if line.startswith(b"data_"):
                if selected:
                    break
                if line.strip() == marker:
                    selected.append(line)
            elif selected:
                selected.append(line)
    if not selected:
        return None
    with NamedTemporaryFile(dir=cache, suffix=".cif", delete=False) as out:
        staged = Path(out.name)
        out.writelines(selected)
    try:
        component = ComponentLibrary(source, staged).lookup(name)
        if component is None or not component.atoms:
            raise ValueError(f"cached wwPDB entry {name} lacks a named chemistry graph")
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)
    return cache


def _cluster(source: Path, row: dict, model: int, ph: float, ccd: Path | None, smiles: str | None) -> dict:
    chain, number, name = _identity(row)
    result = build_cluster(
        source, chain_name=chain, seqid=number, resname=name,
        model_number=model, ph=ph, ccd_path=ccd, smiles=smiles,
    )
    component, = result["components"]
    if any(atom["role"] != "core" for atom in result["atoms"]):
        raise ValueError(f"{chain}:{number}:{name} does not have an independent component graph")
    if smiles is None and not component["component_source"].startswith(("CCD:", "embedded CCD:")):
        raise ValueError(f"{chain}:{number}:{name} needs a Chemical Component Dictionary definition "
                         "in downloads/ccd or supplied with --ccd")
    return result


def _graph(cluster: dict) -> tuple:
    atoms = tuple(sorted((atom["name"], atom["element"], atom["formal_charge"]) for atom in cluster["atoms"]))
    bonds = tuple(sorted(
        (tuple(sorted(cluster["atoms"][i]["name"] for i in bond["atoms"])), bond["order"])
        for bond in cluster["bonds"]
    ))
    return cluster["charge"], atoms, bonds


def combine_clusters(first: dict | None, second: dict) -> dict:
    """Extend the OpenMM source map for independent components."""
    if first is None:
        return second
    offset = len(first["atoms"])
    atoms = []
    for index, original in enumerate(second["atoms"], start=offset):
        atom = {**original, "qm_index": index}
        if atom.get("parent_qm_index") is not None:
            atom["parent_qm_index"] += offset
        atoms.append(atom)
    bonds = [{**bond, "atoms": [offset + index for index in bond["atoms"]]} for bond in second["bonds"]]
    combined_atoms = first["atoms"] + atoms
    source_map = {}
    qm_to_source = []
    identities = set()
    for index, atom in enumerate(combined_atoms):
        source = atom.get("source") or {}
        source_index = source.get("model_atom_index")
        qm_to_source.append(source_index)
        if source:
            identity = (source["chain"], source["residue"], source["resname"], source["atom"])
            if identity in identities or source_index is not None and str(source_index) in source_map:
                raise ValueError("two parameter sources describe the same input atom")
            identities.add(identity)
        if source_index is not None:
            source_map[str(source_index)] = index
    return {
        **first, "atoms": combined_atoms, "bonds": first.get("bonds", []) + bonds,
        "atom_map": {"source_to_qm": source_map, "qm_to_source": qm_to_source},
        "components": list(first.get("components", ())) + second["components"],
        "automatic_component_maps": True,
    }


def _molecule(cluster: dict) -> tuple[Chem.Mol, list[str], list[set[int]]]:
    atoms = cluster["atoms"]
    molecule = Chem.RWMol()
    conformer = Chem.Conformer(len(atoms))
    neighbors = [set() for _ in atoms]
    names = [atom["name"] for atom in atoms]
    if len(set(names)) != len(names):
        raise ValueError("GAFF2 requires unique atom names in a ligand")
    for index, atom in enumerate(atoms):
        native = Chem.Atom(atom["element"])
        native.SetNoImplicit(True)
        native.SetFormalCharge(atom["formal_charge"])
        molecule.AddAtom(native)
        conformer.SetAtomPosition(index, tuple(atom["position_angstrom"]))
    for row in cluster["bonds"]:
        first, second = row["atoms"]
        molecule.AddBond(first, second, _FORMAL_BONDS[row["order"]])
        neighbors[first].add(second)
        neighbors[second].add(first)
    molecule.AddConformer(conformer)
    Chem.SanitizeMol(molecule)
    if len(Chem.GetMolFrags(molecule)) != 1 or any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
        raise ValueError("automatic GAFF2 typing requires a connected, closed-shell molecule")
    return molecule, names, neighbors


def _execute(amber: Path, work: Path, command: list[str]) -> str:
    log = work / f"{command[0]}.log"
    binary = amber / "bin" / command[0]
    env = {**os.environ, "AMBERHOME": str(amber), "OMP_NUM_THREADS": "1"}
    with log.open("wb") as stream:
        result = subprocess.run([str(binary), *command[1:]], cwd=work, env=env,
                                stdout=stream, stderr=subprocess.STDOUT, timeout=600)
    if result.returncode != 0:
        raise ValueError(f"{binary.name} failed with exit code {result.returncode}. See {log}")
    return log.read_text(errors="replace")


def _rename_mol2(path: Path, positions: np.ndarray, names: list[str], charges: list[float]) -> None:
    lines = path.read_text().splitlines()
    atom_section = False
    mapped = set()
    for i, line in enumerate(lines):
        if line.startswith("@"):
            atom_section = line == "@<TRIPOS>ATOM"
        elif atom_section and line.strip():
            values = line.split()
            xyz = np.asarray(values[2:5], dtype=float)
            matches = np.flatnonzero(np.linalg.norm(positions - xyz, axis=1) <= 0.002)
            if len(matches) != 1 or matches[0] in mapped:
                raise ValueError("Antechamber did not preserve an unambiguous ligand atom map")
            index = matches[0]
            mapped.add(index)
            values[1], values[8] = names[index], f"{charges[index]:.10f}"
            lines[i] = " ".join(values)
    if len(mapped) != len(names):
        raise ValueError("Antechamber returned an incomplete ligand atom map")
    path.with_name("ligand.mol2").write_text("\n".join(lines) + "\n")


def _amber_template(cluster: dict, work: Path) -> dict:
    amber = tool_path("ambertools").resolve()
    if not all((amber / "bin" / binary).is_file() for binary in _AMBER_TOOLS):
        raise FileNotFoundError(f"project AmberTools 26 is required in {amber}")
    residue = cluster["residue"]["resname"]
    atoms = cluster["atoms"]
    if not re.fullmatch(r"[A-Za-z0-9]{1,5}", residue):
        raise ValueError(f"cannot assign a native GAFF2 residue name for {residue!r}")
    if (cluster["multiplicity"] != 1 or cluster["electronic_state"].get("metals")
            or not {atom["element"] for atom in atoms} <= _ORGANIC_ELEMENTS):
        raise ValueError(f"{residue} requires a parameter set matched to its elements and electronic state")
    molecule, names, neighbors = _molecule(cluster)
    work.mkdir(parents=True, exist_ok=True)
    with artifact_lock(work / "parameters.lock"):
        return _build_amber_template(cluster, work, amber, residue, molecule, names, neighbors)


def _build_amber_template(cluster, work, amber, residue, molecule, names, neighbors) -> dict:
    manifest = work / "parameterization.json"
    qm_dir = work / "qm"
    options = QmWorkflowOptions(keep_conformers=1, scan_points=0,
                                basis="def2-SVPD" if cluster["charge"] < 0 else "def2-SVP")
    installation = resolve_orca(None, esp=options.esp)
    plan = {
        "cluster_sha256": fingerprint(cluster), "implementation_sha256": digest_file(Path(__file__)),
        "qm_options": asdict(options), "orca_software": installation.software(esp=options.esp),
        "resp_input_validation": "ordered_atomic_identity",
        "ambertools": {name: digest_file(amber / "bin" / name) for name in _AMBER_TOOLS},
    }
    if manifest.is_file():
        report = read_json(manifest)
        if report["plan"] == plan and all((work / path).is_file() and digest_file(work / path) == sha
                                          for path, sha in report["artifact_sha256"].items()):
            return report
    qm = run_qm_workflow(cluster, qm_dir, installation, options=options, retries=2, timeout=1800)
    profile = next(profile for profile in qm["conformers"] if profile["id"] == qm["lowest_energy_conformer"])
    esp = read_json(qm_dir / profile["esp"])
    _write_gaff2_template(cluster, work, amber, residue, molecule, names, neighbors, [esp])
    report = {
        "schema_version": 1, "plan": plan, "template": "ligand.xml",
        "strategy": "GAFF2 with ORCA RESP", "bonded_parameters": "native GAFF2",
        "total_charge_e": cluster["charge"], "multiplicity": cluster["multiplicity"],
        "charge_method": f"{options.esp_method}/{options.esp_basis}",
        "microstate_source": cluster["components"][0]["component_source"],
        "qm": "qm/qm-result.json", "charge_fit": "resp-fit.json",
    }
    report["artifact_sha256"] = artifact_digests(work, [
        "ligand.xml", "ligand.parm7", "ligand.rst7", "ligand.mol2", "ligand.frcmod",
        "resp-fit.json", "qm/cluster.json", "qm/qm-result.json", Path("qm") / profile["esp"],
    ])
    write_json(manifest, report)
    return report


def _write_gaff2_template(cluster, work, amber, residue, molecule, names, neighbors, esp, *,
                          equivalence_groups=None, charge_reference=None) -> None:
    """Fit mapped ESP data and write a native Amber and OpenMM residue template."""
    atoms = cluster["atoms"]
    if equivalence_groups is None:
        ranks = defaultdict(list)
        for index, rank in enumerate(Chem.CanonicalRankAtoms(molecule, breakTies=False)):
            ranks[rank].append(index)
        equivalence_groups = [group for group in ranks.values() if len(group) > 1]
    positions = molecule.GetConformer().GetPositions()
    reference = {**(charge_reference or {}), "equivalence_groups": equivalence_groups}
    fitted, diagnostics = fit_charges(
        cluster, atoms, positions, neighbors, esp, "amber19sb", reference, {}, {},
    )
    charges = [row["charge_e"] for row in fitted]
    if abs(sum(charges) - cluster["charge"]) > 1e-8:
        raise ValueError("the fitted charges do not sum to the ligand's formal charge")
    write_json(work / "resp-fit.json", {"atoms": dict(zip(names, charges, strict=True)), "fit": diagnostics})
    Chem.MolToMolFile(molecule, str(work / "ligand.mol"))
    (work / "resp-qin.txt").write_text("".join(f"{charge:16.8f}\n" for charge in charges))
    _execute(amber, work, [
        "antechamber", "-fi", "mdl", "-i", "ligand.mol", "-fo", "mol2", "-o", "antechamber.mol2",
        "-at", "gaff2", "-nc", str(cluster["charge"]), "-rn", residue, "-c", "rc", "-cf", "resp-qin.txt",
        "-pf", "y", "-s", "2",
    ])
    _rename_mol2(work / "antechamber.mol2", positions, names, charges)
    _execute(amber, work, ["parmchk2", "-f", "mol2", "-i", "ligand.mol2", "-o", "ligand.frcmod", "-s", "2"])
    if "ATTN" in (work / "ligand.frcmod").read_text():
        raise ValueError(f"GAFF2 has unresolved parameter assignments. See {work / 'ligand.frcmod'}")
    (work / "leap.in").write_text(
        "source leaprc.gaff2\nloadAmberParams ligand.frcmod\n"
        "lig=loadMol2 ligand.mol2\ncheck lig\nsaveAmberParm lig ligand.parm7 ligand.rst7\nquit\n"
    )
    output = _execute(amber, work, ["tleap", "-f", "leap.in"])
    if not re.search(r"Exiting LEaP: Errors = 0\b", output):
        raise ValueError(f"LEaP did not verify the ligand force field. See {work / 'tleap.log'}")
    model = parmed.load_file(str(work / "ligand.parm7"))
    named_atoms = {atom.name: atom for atom in model.atoms}
    if (set(named_atoms) != set(names) or len(model.residues) != 1
            or any(named_atoms[name].element_name != row["element"] for name, row in zip(names, atoms, strict=True))
            or any(abs(named_atoms[name].charge - charge) > 1e-6 for name, charge in zip(names, charges, strict=True))):
        raise ValueError("the native Amber topology did not preserve the named atoms and fitted charges")
    parameters = ParameterSet.from_structure(model)
    parameters.residues[residue] = ResidueTemplate.from_residue(model.residues[0])
    mm_xml = OpenMMParameterSet.from_parameterset(parameters, unique_atom_types=True)
    mm_xml.write(str(work / "ligand.xml"), write_unused=False)


def resolve_template(
    source: Path, output_dir: Path, missing: dict[str, str], *, forcefield: str,
    model: int, ph: float, ccd: Path | None, catalog: Path | None, preserve_hydrogens: bool,
) -> tuple[list[dict], tuple[Path, ...], str | None, dict]:
    analysis = analyze_structure(source, model_number=model, ccd_path=ccd)
    name = missing["name"]
    rows = [row for row in analysis["residues"] if row["resname"] == name]
    if not rows or any(row["category"] != "ligand" for row in rows):
        raise ValueError(f"automatic ligand parameterization cannot type {name} as an isolated ligand")
    _assert_isolated(rows, analysis)
    try:
        path = catalog_path(catalog)
    except FileNotFoundError:
        if catalog is not None:
            raise
        entries = []
    else:
        entries = [entry for entry in find_parameters(path, None, forcefield)
                   if entry.record["scope"]["kind"] == "component"
                   and entry.record["scope"].get("residue") == name]
    if len(entries) > 1:
        raise ValueError(f"several local parameter states exist for {name}; select a verified --preset")
    common = {"residue": name, "instances": [list(_identity(row)) for row in rows]}
    if entries:
        entry, = entries
        scope = entry.record["scope"]
        files = entry.build_files(source, model)
        if files["parameters"] or not files["template"]:
            raise ValueError(f"{entry.id} requires a site-specific mapping")
        graphs = [_cluster(source, row, model, ph, ccd, scope["smiles"]) for row in rows] if scope.get("smiles") else []
        if preserve_hydrogens and any(atom["source"] is None for graph in graphs for atom in graph["atoms"]):
            raise ValueError(f"{name} needs ligand hydrogens for the selected template")
        return graphs, files["template"], scope.get("template_name"), {
            **common, "strategy": "verified parameter catalog", "id": entry.id,
            "revision": entry.record["revision"], "catalog": str(path),
            "microstates": [graph["components"][0].get("ligand_microstate") for graph in graphs],
        }
    if forcefield != "amber19sb":
        raise ValueError(f"{name} needs a verified native CHARMM/CGenFF template for this chemical state")
    ccd = _cached_ccd(source, name, ccd)
    graphs = [_cluster(source, row, model, ph, ccd, None) for row in rows]
    first = graphs[0]
    if any(_graph(cluster) != _graph(first) for cluster in graphs[1:]):
        raise ValueError(f"{name} has multiple named graphs or microstates in the selected model")
    if preserve_hydrogens and any(atom["source"] is None for cluster in graphs for atom in cluster["atoms"]):
        raise ValueError(f"{name} needs ligand hydrogens for parameterization")
    work = output_dir / "auto-parameters" / f"{name}-{fingerprint(first)[:16]}"
    generated = _amber_template(first, work)
    return graphs, (work / generated["template"],), name, {
        **common, "strategy": generated["strategy"], "record": str((work / "parameterization.json").relative_to(output_dir)),
        "microstates": [graph["components"][0].get("ligand_microstate") for graph in graphs],
    }
