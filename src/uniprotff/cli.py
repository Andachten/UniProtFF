"""Structure, ORCA, force-field fitting and simulation validation commands."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .chemistry import analyze_structure
from .cluster import build_cluster
from .cluster_identity import bound_atom_count, cluster_binding
from .elements import coverage_text, element_coverage
from .fitting import fit_cluster
from .ncaa import ncaa_catalog, ncaa_text
from .orca import OrcaSettings, load_xyz, prepare_job, run_job
from .parameters import catalog_path, find_parameters
from .pipeline import read_config, run_pipeline, validate_and_export
from .qm_artifacts import DihedralScan
from .qm_workflow import cluster_atoms, run_qm_workflow
from .quality import run_quality_control
from .references import read_cgenff_reference, write_cgenff_openmm_xml
from .slurm import SlurmOptions
from .storage import artifact_digests, read_json, write_json
from .structures import inspect_structure, isolate_residue
from .topology import assemble_topology, normalize_forcefield


_STRUCTURE_SUFFIXES = (".pdb", ".cif", ".mmcif", ".ent")
_METAL_MODELS = ("auto", "nonbonded", "bonded", "12-6-4")


def _optional_json(path: Path | None) -> dict | None:
    return read_json(path, versioned=False) if path else None


def _with_file(result: dict, path: Path | None) -> dict:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, result)
    return result


def _inspect(args: argparse.Namespace) -> dict:
    return inspect_structure(args.structure, args.model)


def _chemical_settings(args: argparse.Namespace) -> dict:
    return dict(model_number=args.model, altloc=args.altloc, ccd_path=args.ccd, overrides=_optional_json(args.overrides))


def _analyze(args: argparse.Namespace) -> dict:
    result = analyze_structure(args.structure, **_chemical_settings(args))
    return _with_file({"schema_version": 1, **result}, args.output)


def _show(args: argparse.Namespace) -> dict:
    result = analyze_structure(args.structure, **_chemical_settings(args))
    if args.site is not None and args.view is None:
        raise ValueError("--site selects the chromophore to render with --view")
    if args.view is not None:
        from .chromophore import render_chromophore

        chain, residue = args.site or (None, None)
        result["view"] = render_chromophore(
            args.structure, args.view, model_number=args.model,
            chain=chain, residue=residue, ccd_path=args.ccd, analysis=result,
        )
    return _with_file(result, args.output)


def _site_label(site: dict) -> str:
    return f"{site['chain'] or '_'}:{site['residue']}:{site['resname']}"


def _show_text(result: dict) -> str:
    lines = [result["source"], f"Model {result['model']}/{result['model_count']}"]
    lines.append("Residues   " + "   ".join(
        f"{name.replace('_', ' ')} {count}" for name, count in result["residue_counts"].items()
    ))
    chromophores = result.get("chromophores", [])
    chromophore_labels = {_site_label(row) for row in chromophores}
    for row in chromophores:
        lines.append(f"Chromophore  {_site_label(row)}  {row['name']}")
    for row in result["residues"]:
        label = _site_label(row)
        if row["category"] in {"modified_amino_acid", "ligand"} and label not in chromophore_labels:
            detail = (row["modification"] or row["category"]).replace("_", " ")
            lines.append(f"Component    {label}  {detail}")
    for row in result["metals"]:
        oxidation = row.get("oxidation_state")
        charge = f"oxidation state {oxidation:+d}" if oxidation is not None else "oxidation state undetermined"
        lines.append(
            f"Metal        {_site_label(row['source'])}  atom {row['model_atom_index']}  "
            f"{charge}, {len(row['donors'])} donors, {row['geometry']}"
        )
    for link in result["connections"]:
        if link["kind"] != "covalent" or link["peptide"]:
            continue
        first, second = link["atoms"]
        subtype = link.get("subtype")
        if not subtype:
            subtype = "disulfide" if first["atom"] == second["atom"] == "SG" else "covalent"
        distance = link.get("distance_angstrom")
        geometry = f"  {distance:.2f} Å" if distance is not None else ""
        lines.append(
            f"Link         {_site_label(first)}/{first['atom']} – {_site_label(second)}/{second['atom']}  "
            f"{subtype}{geometry}  [{link['source']}]"
        )
    if result["unresolved_connections"]:
        lines.append(f"Unresolved annotations  {len(result['unresolved_connections'])}  (show --json for details)")
    if "view" in result:
        lines.append(f"View         {result['view']['path']}")
    return "\n".join(lines)


def _author_site(value: str) -> tuple[str, str]:
    chain, separator, residue = value.rpartition(":")
    if not separator or not residue:
        raise argparse.ArgumentTypeError("use CHAIN:RESIDUE, such as A:66")
    return chain, residue


def _metal_site(value: str) -> tuple[int, str]:
    index, _, mode = value.partition("=")
    if not index.isdecimal() or int(index) < 1 or mode not in _METAL_MODELS:
        raise argparse.ArgumentTypeError("use ATOM=auto, ATOM=nonbonded or ATOM=bonded")
    return int(index), mode


def _cluster(args: argparse.Namespace) -> dict:
    result = build_cluster(
        args.structure, chain_name=args.chain, seqid=args.residue, resname=args.resname,
        smiles=args.smiles, ph=args.ph, charge=args.charge, multiplicity=args.multiplicity,
        max_atoms=args.max_atoms, compact_environment=not args.full_environment, **_chemical_settings(args),
    )
    return _with_file(result, args.output)


def _element_basis(value: str) -> tuple[str, str]:
    element, separator, basis = value.partition("=")
    if not element or not separator or not basis:
        raise argparse.ArgumentTypeError("use ELEMENT=BASIS, such as Th=SARC-DKH-TZVP")
    return element.capitalize(), basis


def _prepare(args: argparse.Namespace) -> dict:
    suffix = args.structure.suffix.lower()
    charge, multiplicity = args.charge, args.multiplicity
    if suffix in (".xyz", ".json"):
        if args.model != 1 or any(value is not None for value in (args.chain, args.residue, args.resname, args.altloc)):
            raise ValueError("model and residue selectors apply to PDB/mmCIF inputs")
        if suffix == ".xyz":
            atoms = load_xyz(args.structure)
        else:
            cluster = read_json(args.structure)
            atoms = cluster_atoms(cluster)
            charge = cluster["charge"] if charge is None else charge
            multiplicity = cluster["multiplicity"] if multiplicity is None else multiplicity
    else:
        if args.chain is None or args.residue is None:
            raise ValueError("PDB/mmCIF inputs require --chain and --residue")
        atoms = isolate_residue(
            args.structure, chain_name=args.chain, seqid=args.residue, resname=args.resname,
            model_number=args.model, altloc=args.altloc,
        )
    if charge is None or multiplicity is None:
        raise ValueError("PDB/mmCIF and XYZ inputs require --charge and --multiplicity")
    if (args.scan_atoms is None) != (args.scan_angles is None):
        raise ValueError("--scan-atoms and --scan-angles must be provided together")
    scan = DihedralScan(tuple(args.scan_atoms), tuple(args.scan_angles)) if args.scan_atoms is not None else None
    overrides = dict(args.basis_on)
    if len(overrides) != len(args.basis_on):
        raise ValueError("specify each element in --basis-on once")
    settings = OrcaSettings(
        charge=charge, multiplicity=multiplicity, method=args.method, basis=args.basis or None,
        task=args.task, nprocs=args.nprocs, memory_mib_per_core=args.memory_mib_per_core,
        scan=scan, relativistic=args.relativity, element_basis=overrides or None,
    )
    return prepare_job(args.job_dir, atoms, args.structure, settings)


def _execution(args: argparse.Namespace) -> dict:
    slurm = None
    if args.executor == "slurm":
        slurm = SlurmOptions(args.partition, args.account, args.walltime, args.poll_seconds)
    return dict(timeout=args.timeout, retries=args.retries, slurm=slurm)


def _run(args: argparse.Namespace) -> dict:
    return run_job(args.job_dir, args.orca, rerun=args.rerun, **_execution(args))


def _qm(args: argparse.Namespace) -> dict:
    config = read_config(args.settings)
    return run_qm_workflow(
        read_json(args.cluster), args.output_dir, args.orca,
        options=config.get("quantum", config),
        extra_conformers=args.conformer, **_execution(args),
    )


def _fit(args: argparse.Namespace) -> dict:
    result = fit_cluster(
        read_json(args.cluster),
        forcefield=args.forcefield, hessian_path=args.hessian, esp_paths=args.esp,
        scan_paths=args.scan, cmap_paths=args.cmap, reference=args.reference,
    )
    return _with_file(result, args.output)


def _cgenff(args: argparse.Namespace) -> dict:
    if args.atom_map is None and args.xml_out is None:
        raise ValueError("provide a CGenFF atom map and/or an XML output destination")
    if args.reference_out is not None and args.atom_map is None:
        raise ValueError("a CGenFF indexed reference output needs --atom-map")
    result = {"schema_version": 1}
    if args.atom_map is not None:
        data = read_json(args.atom_map, versioned=False)
        mapping = {int(index): atom for index, atom in data.get("atom_templates", data).items()}
        reference = read_cgenff_reference(args.files, atom_templates=mapping)
        result["reference"] = _with_file({"schema_version": 1, **reference}, args.reference_out)
    if args.xml_out is not None:
        if not args.residue:
            raise ValueError("CGenFF XML conversion needs --residue")
        args.xml_out.parent.mkdir(parents=True, exist_ok=True)
        result["xml"] = write_cgenff_openmm_xml(
            args.files, args.xml_out, residue_names=args.residue, parent_classes=args.parent_class,
        )
    return result


def _parameters(args: argparse.Namespace) -> dict:
    path = catalog_path(args.catalog)
    entries = find_parameters(path, args.id, args.forcefield)
    rows = []
    for entry in entries:
        record = dict(entry.record)
        if args.verify:
            record["verified_files"] = entry.verify()
        rows.append(record)
    return {"schema_version": 1, "catalog": str(path), "entries": rows}


def _parameter_text(result: dict, *, detail: bool) -> str:
    lines = [result["catalog"]]
    for entry in result["entries"]:
        state = entry["chemical_state"]
        family = "ff19SB" if entry["forcefield"] == "amber19sb" else "CHARMM36m"
        label = f"{entry['id']} (r{entry['revision']})  {family} / {entry['water_model']}"
        description = f"{state['label']}, {state['net_charge_e']:+g} e  [{entry['scope']['kind']}]"
        if "production_ns" in entry:
            description += f"  {entry['production_ns']:g} ns"
        if "verified_files" in entry:
            description += f"  {entry['verified_files']} files verified"
        lines.append(f"{label}  {description}")
        if detail:
            lines.append(f"  {entry['source']['description']}")
            for role, files in entry["files"].items():
                for item in files:
                    lines.append(f"  {role:<14s} {Path(result['catalog']).parent / item['path']}")
    return "\n".join(lines)


def _native_catalog_site(args: argparse.Namespace, output: Path, entry, *, padding, salt, cutoff):
    from tempfile import mkdtemp

    from .c_type_heme import assemble_c_type_heme_amber

    evidence_path, = entry.files("electronic_state")
    evidence = read_json(evidence_path)
    solution_ph = evidence["solution_ph"]
    if (args.ph not in {7.0, solution_ph} or args.preserve_hydrogens or args.protonation == "propka"
            or args.metal_model not in {None, "auto", "bonded"} or args.metal_site):
        raise ValueError(f"{entry.id} requires its registered fixed protonation and bonded state at pH {solution_ph:g}")
    root = output.resolve() / "native-sites" / entry.id
    root.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix="assembly-", dir=root))
    return assemble_c_type_heme_amber(
        args.structure, work, model_number=args.model, oxidation_evidence=evidence["oxidation_evidence"],
        ionize_modeled_acids=evidence["ionize_modeled_acids"], solution_ph=solution_ph,
        padding_nm=padding, ionic_strength_molar=0.0 if salt is None else salt, cutoff_nm=cutoff,
    )


def _assemble_input(args: argparse.Namespace, output_dir: Path | None = None):
    quick = args.command == "build"
    auto_output = output_dir.resolve() if quick and output_dir is not None and args.auto_param else None
    native_entry = None
    cluster = read_json(args.cluster) if args.cluster else None
    ph = args.ph if args.ph is not None else cluster.get("ph") if cluster else None
    parameters = read_json(args.parameters) if args.parameters else None
    preparation = getattr(args, "preparation_report", None)
    templates = list(args.template)
    residue_templates = {}
    hydrogen_templates = []
    selected = []
    auto_sites = []
    presets = args.preset
    preserve_hydrogens = args.preserve_hydrogens
    if auto_output is not None and not (presets or cluster or parameters):
        from .storage import digest_file

        try:
            local_catalog = catalog_path(args.catalog)
        except FileNotFoundError:
            if args.catalog is not None:
                raise
        else:
            source_hash = digest_file(args.structure)
            auto_sites = [entry.id for entry in find_parameters(local_catalog, None, args.forcefield)
                         if entry.record["scope"]["kind"] == "site"
                         and entry.record["scope"]["structure_sha256"] == source_hash
                         and entry.record["scope"]["model"] == args.model]
            if len(auto_sites) > 1:
                raise ValueError("several verified parameter sets address this input. Select a --preset")
            presets = auto_sites
    if presets:
        if len(set(presets)) != len(presets):
            raise ValueError("specify each --preset once")
        path = catalog_path(args.catalog)
        for identity in presets:
            entry, = find_parameters(path, identity, args.forcefield)
            scope = entry.record["scope"]
            if preparation is not None and scope["kind"] == "site" and "parameters" in entry.record["files"]:
                files = entry.build_files(Path(preparation["source"]), preparation["source_model"])
            else:
                files = entry.build_files(args.structure, args.model)
            if scope.get("native_workflow"):
                if len(presets) != 1 or templates or cluster is not None or parameters is not None:
                    raise ValueError(f"{entry.id} already supplies the complete mapped native topology")
                native_entry = entry
            if scope.get("requires_explicit_hydrogens"):
                if ph is None:
                    ph = scope["ph"]
                if ph != scope["ph"]:
                    raise ValueError(f"{entry.id} uses the registered explicit pH {scope['ph']:g} state")
                preserve_hydrogens = True
            if template_name := scope.get("template_name"):
                residue = scope["residue"]
                previous = residue_templates.setdefault(residue, template_name)
                if previous != template_name:
                    raise ValueError(f"two presets select different templates for residue {residue}")
            templates.extend(files["template"])
            if "smiles" in scope:
                hydrogen_templates.append(scope)
            if files["parameters"]:
                if cluster is not None or parameters is not None:
                    raise ValueError("select one mapped parameter set from --preset or --cluster and --params")
                cluster = read_json(files["cluster"][0])
                if ph is None:
                    ph = cluster.get("ph")
                parameters = read_json(files["parameters"][0])
            selected.append({"catalog": str(path), "id": entry.id, "revision": entry.record["revision"]})
    args = argparse.Namespace(**{**vars(args), "ph": 7.0 if ph is None else ph})
    if cluster is None and hydrogen_templates and not preserve_hydrogens:
        if len(hydrogen_templates) > 1:
            raise ValueError("use structures with explicit ligand hydrogens when choosing multiple small-molecule presets")
        scope, = hydrogen_templates
        analysis = analyze_structure(args.structure, model_number=args.model)
        residues = [record for record in analysis["residues"] if record["resname"] == scope["residue"]]
        if len(residues) != 1:
            raise ValueError(f"the preset expects exactly one {scope['residue']} residue for automatic hydrogen placement")
        selected_residue, = residues
        cluster = build_cluster(
            args.structure, chain_name=selected_residue["chain"], seqid=selected_residue["residue"],
            resname=scope["residue"], smiles=scope["smiles"],
            model_number=args.model, ph=args.ph, protonation_method=args.protonation,
        )
    if preparation is not None and cluster is not None:
        from .preparation import remap_prepared_cluster

        count = bound_atom_count(cluster, parameters) if parameters else None
        prepared_cluster = remap_prepared_cluster(cluster, preparation)
        if prepared_cluster is not cluster and count is not None:
            parameters = {
                **parameters,
                "cluster_binding": cluster_binding(prepared_cluster, atom_count=count),
                "original_cluster_binding": cluster_binding(cluster, atom_count=count),
            }
        cluster = prepared_cluster
    padding, salt, cutoff = args.solvent_padding_nm, args.ionic_strength_molar, args.cutoff_nm
    if quick and args.dry and (padding is not None or salt not in (None, 0)):
        raise ValueError("--dry cannot be combined with solvent padding or a salt concentration")
    if quick and not args.dry:
        native_defaults = native_entry.record["scope"].get("solvation", {}) if native_entry is not None else {}
        padding = native_defaults.get("padding_nm", 1.35) if padding is None else padding
        salt = native_defaults.get("ionic_strength_molar", 0.15) if salt is None else salt
    if cutoff is None:
        cutoff = 1.2 if args.forcefield == "charmm36m" else 1.0
    metal_options = {}
    if args.metal_model is not None:
        metal_options["metal_model"] = args.metal_model
    if args.metal_site:
        sites = dict(args.metal_site)
        if len(sites) != len(args.metal_site):
            raise ValueError("specify each --metal-site atom index once")
        metal_options["metal_site_models"] = sites
    automatic = [
        {"residue": record["id"], "id": record["id"], "strategy": "verified atom-mapped site",
         "revision": record["revision"], "catalog": record["catalog"]}
        for record in selected if record["id"] in auto_sites
    ]
    if native_entry is not None:
        from .protonation import record_template_protonation

        ir = _native_catalog_site(args, output_dir, native_entry, padding=padding, salt=salt, cutoff=cutoff)
        evidence, = native_entry.files("electronic_state")
        record_template_protonation(ir, read_json(evidence)["solution_ph"], "verified native metal-site parameter entry")
        ir.provenance["parameter_catalog"] = selected
        if auto_output is not None:
            ir.provenance["auto_parameterization"] = {"components": automatic, "status": "resolved"}
        return ir, cluster
    processed = set()
    while True:
        try:
            ir = assemble_topology(
                args.structure, forcefield=args.forcefield, cluster=cluster, parameters=parameters,
                template_files=tuple(dict.fromkeys(templates)), residue_template_names=residue_templates,
                solvent_padding_nm=padding,
                ionic_strength_molar=0.0 if salt is None else salt, model_number=args.model,
                ph=args.ph, cutoff_nm=cutoff, add_hydrogens=not preserve_hydrogens,
                protonation_method=args.protonation,
                **metal_options,
            )
            break
        except ValueError as exc:
            if auto_output is None:
                raise
            from .auto_parameterization import combine_clusters, missing_template, resolve_template

            missing = missing_template(str(exc))
            if missing is None or missing["name"] in processed:
                raise
            import gemmi

            if gemmi.find_tabulated_residue(missing["name"]).is_standard():
                raise
            name = missing["name"]
            graphs, files, template_name, record = resolve_template(
                args.structure, auto_output, missing, forcefield=args.forcefield,
                model=args.model, ph=args.ph, ccd=args.ccd, catalog=args.catalog,
                preserve_hydrogens=preserve_hydrogens,
            )
            processed.add(name)
            automatic.append(record)
            templates.extend(files)
            if template_name is not None:
                residue_templates[name] = template_name
            if graphs and parameters and "cluster_binding" not in parameters:
                # Only an archived pair verified by the first assembly attempt can reach here.
                bound_atom_count(cluster, parameters)
                parameters = {**parameters, "cluster_binding": cluster_binding(cluster)}
            for graph in graphs:
                cluster = combine_clusters(cluster, graph)
    if auto_output is not None:
        ir.provenance["auto_parameterization"] = {
            "components": automatic, "status": "resolved" if automatic else "native_or_explicit_templates",
        }
    if selected:
        ir.provenance["parameter_catalog"] = selected
    return ir, cluster


def _quality_config(path: Path | None) -> dict:
    config = read_config(path)
    return config.get("quality", config)


def _prepared_structure(args: argparse.Namespace, output_dir: Path) -> tuple[argparse.Namespace, dict] | None:
    from .preparation import prepare_structure
    from .storage import digest_file, fingerprint

    repair = args.repair
    assembly = args.assembly
    policy = "remove-crystallization" if args.remove_additives else "preserve"
    remove = tuple(args.remove_component)
    keep = tuple(args.keep_component)
    if not (repair or assembly or remove or keep or args.remove_additives):
        return None
    settings = {
        "model_number": args.model, "repair_missing_atoms": repair, "cap_breaks": repair,
        "assembly": assembly, "additive_policy": policy, "remove_components": remove, "keep_components": keep,
    }
    if repair and (ccd := getattr(args, "ccd", None)) is not None:
        settings["ccd_path"] = str(ccd.expanduser().resolve(strict=True))
    key = fingerprint({"source": digest_file(args.structure), "options": settings})[:16]
    directory = output_dir.resolve() / "preparation" / key
    directory.mkdir(parents=True, exist_ok=True)
    report_path = directory / "preparation.json"
    report = prepare_structure(args.structure, directory / "prepared.cif", **settings)
    write_json(report_path, report)
    prepared = argparse.Namespace(**vars(args))
    prepared.structure, prepared.model = Path(report["prepared"]), report["prepared_model_index"]
    prepared.preparation_report = report
    if args.metal_site:
        from collections import defaultdict

        mapped = defaultdict(list)
        for item in report["observed_atom_mapping"]:
            mapped[item["source"]["model_atom_index"]].append(item["prepared"]["model_atom_index"])
        missing = {index for index, _ in args.metal_site if index not in mapped}
        if missing:
            raise ValueError(f"selected metal atoms were removed by structure preparation: {sorted(missing)}")
        prepared.metal_site = [(target, mode) for index, mode in args.metal_site for target in mapped[index]]
    summary = {
        "report": str(report_path.relative_to(output_dir.resolve())), "added_atoms": len(report["added_atoms"]),
        "chain_breaks": len(report["breaks"]), "assembly": report["assembly"], "removed_components": report["removed_components"],
    }
    return prepared, summary


def _record_structure_preparation(ir, output_dir: Path, summary: dict) -> None:
    ir.provenance["structure_preparation"] = summary
    report = read_json(output_dir / summary["report"])
    originals = {row["prepared"]["model_atom_index"]: row["source"] for row in report["observed_atom_mapping"]}
    ir.source_atoms = {index: originals[row["model_atom_index"]] for index, row in ir.source_atoms.items()
                       if row["model_atom_index"] in originals}
    ir.provenance["geometry_reference"] = "observed_atom_coordinates"
    for site in ir.provenance.get("metal_sites", []):
        if site.get("source"):
            site["source"] = originals.get(site["source"]["model_atom_index"], site["source"])


def _assemble(args: argparse.Namespace) -> dict:
    quick = args.command == "build"
    output_dir = args.output_dir
    if output_dir is None:
        stem = Path(args.structure.name.removesuffix(".gz")).stem
        family = "ff19sb" if args.forcefield == "amber19sb" else args.forcefield
        output_dir = Path("runs") / f"{stem}-{family}"
    input_args = args
    effective = _prepared_structure(input_args, output_dir)
    if effective:
        args, preparation = effective
    else:
        preparation = None
    try:
        ir, cluster = _assemble_input(args, output_dir)
    except ValueError as exc:
        if not quick or args.repair or args.cluster or args.parameters or args.preset:
            raise
        import gemmi

        from .auto_parameterization import missing_template

        missing = missing_template(str(exc))
        repairable = missing and gemmi.find_tabulated_residue(missing["name"]).is_standard()
        if not repairable and "unobserved solute heavy atom" not in str(exc):
            raise
        input_args.repair = True
        args, preparation = _prepared_structure(input_args, output_dir)
        ir, cluster = _assemble_input(args, output_dir)
    if preparation is not None:
        _record_structure_preparation(ir, output_dir, preparation)
    parity = quick and args.energy_parity
    if parity:
        if args.format and set(args.format) != {"amber", "gromacs", "openmm"}:
            raise ValueError("--energy-parity requires all three export formats")
        if "metal_1264" in ir.provenance:
            raise ValueError("native Amber 12-6-4 can be exported to Amber and OpenMM")
        formats = ("amber", "gromacs", "openmm")
    elif "metal_1264" in ir.provenance:
        formats = args.format or ("amber", "openmm")
    else:
        formats = args.format or (("gromacs",) if quick else ("amber", "gromacs", "openmm"))
    quality = dict(_quality_config(args.quality))
    if args.repair:
        quality.setdefault("repair_input_angle_outliers", True)
    report = validate_and_export(
        ir, output_dir, formats=formats, quality_options=quality, cluster=cluster, energy_parity=parity,
    )
    if preparation is not None:
        report["structure_preparation"] = preparation
    if protonation := ir.provenance.get("protonation"):
        output = output_dir.resolve() / "protonation-report.json"
        write_json(output, protonation)
        report["protonation"] = {"method": protonation["method"], "ph": protonation["ph"], "report": output.name}
    if quick:
        report = {
            "output_dir": str(output_dir.resolve()),
            **report,
            "metal_sites": ir.provenance.get("metal_sites", []),
        }
        if automatic := ir.provenance.get("auto_parameterization"):
            report["auto_parameterization"] = automatic
        if glycosylation := ir.provenance.get("glycosylation"):
            report["glycan_links"] = glycosylation["links"]
            if modifications := glycosylation.get("modifications"):
                report["glycan_modifications"] = modifications
    return report


def _build_text(result: dict) -> str:
    output = Path(result["output_dir"])
    label = "ff19SB" if result["forcefield"] == "amber19sb" else "CHARMM36m"
    lines = [
        f"{label} / {result['water_model']}",
        f"Quality      {'passed' if result['passed'] else 'failed'}",
        f"Report       {output / result['quality_report']}",
    ]
    for field, label in (("glycan_links", "Glycan bonds"), ("glycan_modifications", "Sugar modifications")):
        if entries := result.get(field):
            counts = {}
            for entry in entries:
                kind = entry["kind"]
                counts[kind] = counts.get(kind, 0) + 1
            lines.append(label + " " + ", ".join(f"{count} {kind}" for kind, count in counts.items()))
    if prep := result.get("structure_preparation"):
        lines.append(f"Preparation  {prep['added_atoms']} atoms added, {prep['chain_breaks']} chain breaks")
        lines.append(f"             {output / prep['report']}")
    if parity := result.get("energy_parity"):
        lines.append(f"Energy parity {parity['status']}  {output / parity['report']}")
    for entry in result.get("auto_parameterization", {}).get("components", []):
        lines.append(f"Parameters   {entry['residue']}  {entry['strategy']}")
    for site in result["metal_sites"]:
        source = site["source"]
        identity = _site_label(source) if source else site["element"]
        lines.append(f"Metal        {identity}  {site['model']}, charge {site['charge_e']:+.3f} e")
    if "exports" in result:
        exports = result["exports"]
        for engine, files in exports["artifacts"].items():
            primary = files.get("topology", files.get("system"))
            if primary:
                lines.append(f"{engine:<12s} {output / exports['directory'] / primary}")
    return "\n".join(lines)


def _simulate(args: argparse.Namespace) -> dict:
    from .simulation import gromacs_executable, run_production

    source = args.build_dir.resolve()
    build_report = source / "simulation-report.json"
    if build_report.is_file():
        report = read_json(build_report)
        if not report.get("passed"):
            raise ValueError(f"build quality control did not pass. See {build_report}")
        record = report["exports"]
        exports = (source / record["directory"]).resolve()
        if not exports.is_relative_to(source):
            raise ValueError(f"export directory is outside the build: {build_report}")
        if "quality_report_sha256" in report:
            quality = report["quality_report"]
            actual = artifact_digests(source, [quality])
            if actual[quality] != report["quality_report_sha256"]:
                raise ValueError(f"build quality report changed since validation. Re-run build for {source}")
        if parity := report.get("energy_parity"):
            actual = artifact_digests(source, [parity["report"]])
            if actual[parity["report"]] != parity["sha256"]:
                raise ValueError(f"energy parity report changed since validation. Re-run build for {source}")
        default_output = source / "md"
    else:
        exports = source
        record = read_json(exports / "export-report.json")
        default_output = source / "md"
    artifacts = record.get("artifacts", {})
    output = (args.output_dir or default_output).resolve()
    engine = args.engine if args.engine != "auto" else "gromacs" if "gromacs" in artifacts else "openmm"
    if engine == "openmm":
        from .openmm_production import run_openmm_production

        if "openmm" not in artifacts:
            raise ValueError("the build did not export an OpenMM system. Use build --format openmm")
        print(f"OpenMM output    {output}", file=sys.stderr, flush=True)
        result = run_openmm_production(
            exports, output, duration_ns=args.ns, gpu=args.gpu, threads=args.threads, seed=args.seed,
            artifacts=artifacts["openmm"], expected_inputs=record.get("artifact_sha256"),
            progress=lambda stage: print(f"  {stage.upper()}", file=sys.stderr, flush=True),
        )
        return {"output_dir": str(output), **result}
    if "gromacs" not in record.get("artifacts", {}):
        raise ValueError("the build did not export GROMACS files. Use build --format gromacs")
    if "artifact_sha256" in record and not (output / "plan.json").is_file():
        names = record["artifacts"]["gromacs"].values()
        expected = {name: record["artifact_sha256"][name] for name in names}
        if artifact_digests(exports, names) != expected:
            raise ValueError(f"GROMACS files changed since export. Re-run build for {source}")
    gmx = args.gmx or gromacs_executable(gpu=args.gpu is not None)
    print(f"GROMACS output   {output}", file=sys.stderr, flush=True)

    def progress(phase: str) -> None:
        print(f"  {phase.upper()}", file=sys.stderr, flush=True)

    result = run_production(
        exports, output, Path(gmx), family=record["forcefield"], duration_ns=args.ns,
        gpu=args.gpu, threads=args.threads, seed=args.seed, progress=progress,
    )
    return {"output_dir": str(output), **result}


def _simulation_text(result: dict) -> str:
    output = Path(result["output_dir"])
    execution = result.get("execution", {})
    production = f"Production   {execution.get('status', 'completed')}"
    if "elapsed_ns" in result:
        production += f"  {result['elapsed_ns']:g} ns"
    if step := result.get("checkpoint_step", result.get("steps")):
        production += f", {step:,} steps"
    if "trajectory_frames" in result:
        production += f", {result['trajectory_frames']:,} frames"
    lines = [production]
    if result.get("engine") == "OpenMM":
        if "trajectories" in result:
            lines.append(f"Trajectories {output} ({len(result['trajectories'])} DCD files)")
        if "checkpoint" in result:
            lines.append(f"Checkpoint   {output / result['checkpoint']}")
    else:
        lines.extend([
            f"Trajectory   {output / 'prod.xtc'}",
            f"Checkpoint   {output / 'prod.cpt'}",
        ])
    if (output / "verification.json").is_file():
        lines.append(f"Report       {output / 'verification.json'}")
    if "evidence" in result:
        lines.append(f"Evidence     {result['evidence']['status']}")
    if qc := result.get("trajectory_qc"):
        lines.append(f"Auto-QC      {qc['status']}  {qc['report']}")
        lines.extend(f"             {reason}" for reason in qc["reasons"])
    return "\n".join(lines)


def _energy_parity(args: argparse.Namespace) -> dict:
    from .energy_parity import run_energy_parity

    root = args.exports
    if not (root / "export-report.json").is_file() and (root / "simulation-report.json").is_file():
        build = root.resolve()
        root = (build / read_json(build / "simulation-report.json")["exports"]["directory"]).resolve()
        if not root.is_relative_to(build):
            raise ValueError("the export directory sits outside its build record")
    default = "periodic-energy-parity" if args.periodic else "energy-parity"
    output = args.output_dir if args.output_dir is not None else root / default
    return run_energy_parity(root, output, gmx=args.gmx, pmemd=args.pmemd, periodic=args.periodic)


def _trajectory_qc(args: argparse.Namespace) -> dict:
    from .trajectory_qc import run_trajectory_qc

    roots = [path / "md" if (path / "md").is_dir() else path for path in args.run_dir]
    reports = [run_trajectory_qc(root, gmx=args.gmx) for root in roots]
    if len(reports) == 1:
        return reports[0]
    from .sampling_precision import combine_sampling_replicates

    return combine_sampling_replicates(reports)


def _qc(args: argparse.Namespace) -> dict:
    prepared = _prepared_structure(args, args.output_dir)
    ir, cluster = _assemble_input(prepared[0] if prepared else args, args.output_dir)
    if prepared:
        _record_structure_preparation(ir, args.output_dir, prepared[1])
    scans = [read_json(path) for path in args.scan]
    quality = dict(_quality_config(args.quality))
    if args.repair:
        quality.setdefault("repair_input_angle_outliers", True)
    return run_quality_control(ir, args.output_dir, cluster=cluster, scans=scans, **quality)


def _pipeline(args: argparse.Namespace) -> dict:
    return run_pipeline(args.settings, args.output_dir, executable=args.orca, **_execution(args))


def _chemical_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("structure", type=Path)
    parser.add_argument("--model", type=int, default=1)
    parser.add_argument("--altloc")
    parser.add_argument("--ccd", type=Path, help="local CCD CIF or component directory")
    parser.add_argument("--overrides", type=Path, help="chemical override JSON file")
    parser.add_argument("-o", "--output", type=Path, help="also write the full JSON report")


def _execution_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--orca", type=Path, help="override the configured ORCA executable")
    parser.add_argument("--timeout", type=float, help="timeout in seconds per ORCA calculation or Slurm wait")
    parser.add_argument("--retries", type=int, default=0, help="number of extra attempts on confirmed failure")
    parser.add_argument("--executor", choices=("local", "slurm"), default="local")
    parser.add_argument("--partition")
    parser.add_argument("--account")
    parser.add_argument("--walltime", help="Slurm walltime")
    parser.add_argument("--poll-seconds", type=float, default=5.0)


def _assembly_args(parser: argparse.ArgumentParser, *, quick: bool = False) -> None:
    parser.add_argument("structure", type=Path)
    parser.add_argument("--ff", "--forcefield", dest="forcefield", type=normalize_forcefield,
                        default="ff19sb", metavar="{ff19sb,charmm36m}", help="parent force field (default ff19sb)")
    parser.add_argument("--cluster", type=Path, help="mapped local cluster JSON")
    parser.add_argument("--params", "--parameters", dest="parameters", type=Path, help="fitted parameter JSON")
    parser.add_argument("--template", type=Path, action="append", default=[], help="extra OpenMM XML template")
    parser.add_argument("--preset", action="append", default=[], metavar="ID", help="apply a verified local parameter entry")
    parser.add_argument("--catalog", type=Path, help="parameter catalog path (default parameters/catalog.json)")
    parser.add_argument("--model", type=int, default=1)
    parser.add_argument("--ph", type=float, help="solution pH (inherit a mapped cluster or use 7.0)")
    parser.add_argument("--protonation", choices=("auto", "model", "propka"), default="auto",
                        help="protein protonation method (auto uses environment pKa where supported)")
    parser.add_argument("--padding", "--solvent-padding-nm", dest="solvent_padding_nm", type=float, metavar="NM")
    parser.add_argument("--salt", "--ionic-strength-molar", dest="ionic_strength_molar", type=float, metavar="MOLAR")
    parser.add_argument("--cutoff-nm", type=float, default=None if quick else 1.0)
    parser.add_argument("--metal-model", choices=_METAL_MODELS, help="metal Hamiltonian (default auto)")
    parser.add_argument("--metal-site", type=_metal_site, action="append", default=[], metavar="ATOM=MODE",
                        help="override one metal using its model atom index from show")
    parser.add_argument("--repair", action="store_true", help="repair missing atoms in standard and supported modified residues, and cap peptide breaks")
    parser.add_argument("--assembly", metavar="ID", help="build a deposited mmCIF biological assembly")
    parser.add_argument("--remove-additives", action="store_true", help="remove common unbound crystallization additives")
    parser.add_argument("--remove-component", action="append", default=[], metavar="CCD")
    parser.add_argument("--keep-component", action="append", default=[], metavar="CCD")
    parser.add_argument("--preserve-hydrogens", action="store_true")
    parser.add_argument("--quality", type=Path, help="TOML quality settings")
    parser.add_argument("-o", "--output-dir", type=Path, required=not quick,
                        help="result directory" + (" (default runs/STRUCTURE-FORCEFIELD)" if quick else ""))


def _repair_gaps(args: argparse.Namespace) -> dict:
    try:
        from .gap_repair.repair import repair_gaps
        from .model_assets import checkpoint_directory
        import torch
    except ImportError as exc:
        raise RuntimeError("install the project gap extras to repair internal gaps") from exc
    checkpoint = args.checkpoint or checkpoint_directory("esmc" if args.esmc else "esm2")
    default_encoder = not (args.esmc or args.checkpoint or args.encoder)
    fallback = None
    if default_encoder:
        from .model_assets import model_status

        esmc = model_status("esmc")
        if esmc["status"] == "ready":
            fallback = Path(esmc["checkpoint"])
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(previous_threads, 6))
    try:
        return repair_gaps(args.structure, args.output, checkpoint=checkpoint, encoder=args.encoder,
                           report=args.report, model=args.model, chain=args.chain, device=args.device,
                           samples=args.samples, seed=args.seed, fallback_checkpoint=fallback)
    finally:
        torch.set_num_threads(previous_threads)


def _config(args: argparse.Namespace) -> dict:
    from .external_tools import configure_interactively, tool_report, validated_input, write_tool_settings

    if args.config_command == "set":
        write_tool_settings({args.tool: validated_input(args.tool, args.path)})
    elif args.config_command == "unset":
        write_tool_settings({args.tool: None})
    elif args.config_command is None and sys.stdin.isatty():
        configure_interactively()
    return tool_report()


def _doctor(args: argparse.Namespace) -> dict:
    from .doctor import environment_report

    return environment_report(args.require, verify=args.verify)


def _models(args: argparse.Namespace) -> dict:
    from .model_assets import MODELS, download_encoder, model_status

    if args.download:
        result = download_encoder(args.family or "esm2")
        return {"passed": result["status"] == "ready", "models": [result]}
    families = (args.family,) if args.family else MODELS
    return {"models": [model_status(family, verify=args.verify) for family in families]}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="uniprotff",
        usage="uniprotff STRUCTURE [--view FILE] | uniprotff COMMAND [options]",
        description=(
            "Inspect structures and prepare validated molecular simulation inputs.\n\n"
            "Quick start\n"
            "  uniprotff model.cif\n"
            "  uniprotff show gfp.cif --view gfp.png\n"
            "  uniprotff build model.pdb --ff charmm36m -o runs/model\n"
            "  uniprotff simulate runs/model --gpu 0\n"
            "  uniprotff params ethanol --verify\n"
            "  uniprotff ncaa ALY --verify"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    from .doctor import installed_version

    parser.add_argument("--version", action="version", version=installed_version())
    actions = parser.add_subparsers(required=True, dest="command", metavar="COMMAND")

    from .external_tools import TOOLS

    config = actions.add_parser("config", help="set up and inspect external tools")
    config_actions = config.add_subparsers(dest="config_command")
    config_show = config_actions.add_parser("show", help="show saved and detected paths")
    config_show.add_argument("--json", action="store_true")
    config_set = config_actions.add_parser("set", help="validate and save one tool path")
    config_set.add_argument("tool", choices=TOOLS)
    config_set.add_argument("path")
    config_unset = config_actions.add_parser("unset", help="remove a saved tool path")
    config_unset.add_argument("tool", choices=TOOLS)
    config.set_defaults(action=_config, json=False)

    doctor = actions.add_parser("doctor", help="check Python, local resources and engine paths")
    doctor.add_argument("--verify", action="store_true", help="verify catalog and model SHA-256 values")
    doctor.add_argument("--require", action="append", default=[],
                        choices=("gap", "esmc", "gromacs", "amber", "orca", "ambertools", "charmm-native", "ccd"))
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(action=_doctor)

    models = actions.add_parser("models", help="check or download the exact sequence encoder")
    models.add_argument("family", nargs="?", choices=("esm2", "esmc"))
    models.add_argument("--download", action="store_true", help="download pinned encoder files, default esm2")
    models.add_argument("--verify", action="store_true", help="verify SHA-256 values")
    models.add_argument("--json", action="store_true")
    models.set_defaults(action=_models)

    show = actions.add_parser("show", help="summarize special components, metal sites and links")
    _chemical_args(show)
    show.add_argument("--json", action="store_true", help="print the full JSON report")
    show.add_argument("--view", type=Path, help="render the GFP chromophore to a PNG or HTML file")
    show.add_argument("--site", type=_author_site, metavar="CHAIN:RESIDUE",
                      help="choose a chromophore for --view in structures with multiple sites")
    show.set_defaults(action=_show)

    params = actions.add_parser("params", help="look up locally managed force-field parameters")
    params.add_argument("id", nargs="?", help="parameter entry ID")
    params.add_argument("--ff", dest="forcefield", type=normalize_forcefield, metavar="{ff19sb,charmm36m}")
    params.add_argument("--catalog", type=Path)
    params.add_argument("--verify", action="store_true", help="verify local files and recorded production duration")
    params.add_argument("--json", action="store_true", help="print full entries and provenance")
    params.set_defaults(action=_parameters)

    ncaa = actions.add_parser("ncaa", help="list automatic noncanonical amino acid templates and production evidence")
    ncaa.add_argument("code", nargs="?", metavar="CCD", help="wwPDB Chemical Component Dictionary code")
    ncaa.add_argument("--ff", dest="forcefield", type=normalize_forcefield, metavar="{ff19sb,charmm36m}")
    ncaa.add_argument("--catalog", type=Path)
    ncaa.add_argument("--verify", action="store_true", help="check local evidence files and production duration")
    ncaa.add_argument("--json", action="store_true", help="print template details and validation evidence")
    ncaa.set_defaults(action=lambda args: ncaa_catalog(args.code, args.forcefield, args.catalog, verify=args.verify))

    elements = actions.add_parser("elements", help="report experimental PDB elements and verified model coverage")
    elements.add_argument("element", nargs="?", help="periodic table symbol")
    elements.add_argument("--inventory", type=Path, help="alternative verified PDB element inventory")
    elements.add_argument("--catalog", type=Path)
    elements.add_argument("--json", action="store_true", help="print evidence and per-element coverage")
    elements.add_argument("--verify", action="store_true", help="verify the cached CCD and deposited coordinates")
    elements.set_defaults(action=lambda args: element_coverage(
        args.element, args.inventory, args.catalog, verify=args.verify,
    ))

    gaps = actions.add_parser("repair-gaps", help="fill internal protein gaps while preserving experimental atoms")
    gaps.add_argument("structure", type=Path, metavar="STRUCTURE.cif")
    gaps.add_argument("-o", "--output", type=Path, required=True, metavar="REPAIRED.cif")
    gaps.add_argument("--chain", help="only fill gaps in this deposited chain")
    gaps.add_argument("--model", type=int, default=1, help="one-based deposited model number")
    gaps.add_argument("--report", type=Path, help="path to the coordinate preservation and geometry report")
    checkpoints = gaps.add_mutually_exclusive_group()
    checkpoints.add_argument("--checkpoint", type=Path, help="local trained flow directory")
    checkpoints.add_argument("--esmc", action="store_true", help="use the optional ESM-C 300M flow checkpoint")
    gaps.add_argument("--encoder", type=Path, help="override the local sequence encoder directory")
    gaps.add_argument("--device", default="auto", help="auto, cpu or a Torch CUDA device")
    gaps.add_argument("--samples", type=int, default=48, help="flow candidates generated per gap")
    gaps.add_argument("--seed", type=int, default=4182)
    gaps.add_argument("--json", action="store_true", help="print the full JSON report")
    gaps.set_defaults(action=_repair_gaps)

    build = actions.add_parser(
        "build", help="solvate, check and export GROMACS input",
        description="Build a solvated system, run OpenMM QC and export GROMACS input. "
                    "Default water and ions follow the force field with 1.35 nm padding and 0.15 M salt.",
    )
    _assembly_args(build, quick=True)
    build.add_argument("--dry", action="store_true", help="run a dry topology and geometry check")
    build.add_argument("--auto-param", action="store_true",
                       help="fill missing ligand templates from the project catalog or ORCA with GAFF2")
    build.add_argument("--ccd", type=Path, help="extra CCD file or directory for component graphs and repair")
    build.add_argument("--energy-parity", action="store_true", help="export and compare all three engines before accepting")
    build.add_argument("--format", choices=("amber", "gromacs", "openmm"), action="append")
    build.add_argument("--json", action="store_true", help="print the full JSON report")
    build.set_defaults(action=_assemble)

    simulate = actions.add_parser(
        "simulate", help="equilibrate and run verified production dynamics",
        description="Run periodic dynamics from a solvated build. "
                    "Repeat the same command to resume from its checkpoints.",
    )
    simulate.add_argument("build_dir", type=Path, help="output directory from build or its exports directory")
    simulate.add_argument("--ns", type=float, default=10.0, help="production duration in ns (default 10)")
    simulate.add_argument("--engine", choices=("auto", "gromacs", "openmm"), default="auto",
                          help="auto uses an exported native engine (default GROMACS when available)")
    simulate.add_argument("--gpu", type=int, help="GPU device index (default CPU)")
    simulate.add_argument("--threads", type=int, default=2, help="OpenMP threads (default 2)")
    simulate.add_argument("--seed", type=int, default=2026, help="initial velocity and thermostat seed")
    simulate.add_argument("--gmx", type=Path,
                          help="GROMACS 2026.4 executable (defaults to the project installation)")
    simulate.add_argument("-o", "--output-dir", type=Path, help="run directory (default BUILD_DIR/md)")
    simulate.add_argument("--json", action="store_true", help="print the checkpoint verification report")
    simulate.set_defaults(action=_simulate)

    parity = actions.add_parser("energy-parity", help="compare exported energies and periodic production forces")
    parity.add_argument("exports", type=Path, help="build or exports directory with engine files")
    parity.add_argument("--periodic", action="store_true", help="compare periodic production energies and forces on multiple frames")
    parity.add_argument("-o", "--output-dir", type=Path)
    parity.add_argument("--gmx", type=Path, help="override the project GROMACS executable")
    parity.add_argument("--pmemd", type=Path, help="override the Amber 26 PMEMD or Sander executable")
    parity.add_argument("--json", action="store_true")
    parity.set_defaults(action=_energy_parity)

    trajectory = actions.add_parser("trajectory-qc", help="verify production and estimate observable sampling precision")
    trajectory.add_argument("run_dir", type=Path, nargs="+", metavar="RUN",
                            help="simulation directory, or several independently seeded replicates")
    trajectory.add_argument("--gmx", type=Path, help="override the project GROMACS executable")
    trajectory.add_argument("--json", action="store_true")
    trajectory.set_defaults(action=_trajectory_qc)

    inspect_parser = actions.add_parser("inspect", help="inventory residues and annotated links in PDB/mmCIF")
    inspect_parser.add_argument("structure", type=Path)
    inspect_parser.add_argument("--model", type=int, default=1, help="one-based model index")
    inspect_parser.set_defaults(action=_inspect)

    analyze = actions.add_parser("analyze", help="recognize chemical components, links and coordination")
    _chemical_args(analyze)
    analyze.set_defaults(action=_analyze)

    cluster = actions.add_parser("cluster", help="build a chemically completed and mapped local QM cluster")
    _chemical_args(cluster)
    cluster.add_argument("--chain", required=True)
    cluster.add_argument("--residue", required=True)
    cluster.add_argument("--resname")
    cluster.add_argument("--smiles", help="reference chemistry for the selected component")
    cluster.add_argument("--ph", type=float, default=7.0)
    cluster.add_argument("--charge", type=int)
    cluster.add_argument("--multiplicity", type=int)
    cluster.add_argument("--max-atoms", type=int, default=300)
    cluster.add_argument("--full-environment", action="store_true", help="retain whole connected partner residues")
    cluster.set_defaults(action=_cluster)

    prepare = actions.add_parser("prepare", help="prepare a mapped ORCA job from PDB/mmCIF, XYZ or cluster JSON")
    prepare.add_argument("structure", type=Path)
    prepare.add_argument("--model", type=int, default=1)
    prepare.add_argument("--chain")
    prepare.add_argument("--residue", help="author residue number, including an insertion code")
    prepare.add_argument("--resname")
    prepare.add_argument("--altloc")
    prepare.add_argument("--job-dir", type=Path, required=True)
    prepare.add_argument("--charge", type=int)
    prepare.add_argument("--multiplicity", type=int)
    prepare.add_argument("--relativity", choices=("auto", "none", "ecp", "x2c", "dkh", "zora"),
                         default="auto", help="scalar relativistic QM treatment (default auto)")
    prepare.add_argument("--basis-on", type=_element_basis, action="append", default=[], metavar="ELEMENT=BASIS",
                         help="set a recontracted orbital basis for one element")
    prepare.add_argument("--method", default="B3LYP")
    prepare.add_argument("--basis", default="def2-SVP", help="basis keyword; use an empty value for native xTB")
    prepare.add_argument("--task", choices=("energy", "opt", "freq", "opt-freq", "esp", "scan"), default="opt-freq")
    prepare.add_argument("--scan-atoms", nargs=4, type=int, help="zero-based dihedral atom indices")
    prepare.add_argument("--scan-angles", nargs="+", type=float, help="requested scan angles in degrees")
    prepare.add_argument("--nprocs", type=int, default=1)
    prepare.add_argument("--memory-mib-per-core", type=int, default=512)
    prepare.set_defaults(action=_prepare)

    run = actions.add_parser("run", help="execute or resume a prepared ORCA job")
    run.add_argument("job_dir", type=Path)
    _execution_args(run)
    run.add_argument("--rerun", action="store_true")
    run.set_defaults(action=_run)

    qm = actions.add_parser("qm", help="screen conformers and chain ORCA optimization, Hessian, ESP and scans")
    qm.add_argument("cluster", type=Path)
    qm.add_argument("--settings", type=Path, help="TOML quantum settings")
    qm.add_argument("--conformer", type=Path, action="append", default=[])
    qm.add_argument("--output-dir", type=Path, required=True)
    _execution_args(qm)
    qm.set_defaults(action=_qm)

    fit = actions.add_parser("fit", help="fit family-specific mapped QM parameters")
    fit.add_argument("cluster", type=Path)
    fit.add_argument("--forcefield", default="ff19sb")
    fit.add_argument("--hessian", type=Path)
    fit.add_argument("--esp", type=Path, action="append", default=[])
    fit.add_argument("--scan", type=Path, action="append", default=[])
    fit.add_argument("--cmap", type=Path, action="append", default=[])
    fit.add_argument("--reference", type=Path)
    fit.add_argument("--output", type=Path)
    fit.set_defaults(action=_fit)

    cgenff = actions.add_parser("cgenff", help="read native CHARMM RTF/PRM/STR templates and nonbonded parameters")
    cgenff.add_argument("files", type=Path, nargs="+")
    cgenff.add_argument("--atom-map", type=Path, help="JSON of QM indices to [residue template, atom name]")
    cgenff.add_argument("--reference-out", type=Path)
    cgenff.add_argument("--xml-out", type=Path)
    cgenff.add_argument("--residue", action="append", default=[])
    cgenff.add_argument("--parent-class", action="append", default=[])
    cgenff.set_defaults(action=_cgenff)

    assemble = actions.add_parser("assemble", help="assemble, validate and export a typed simulation system")
    _assembly_args(assemble)
    assemble.add_argument("--format", choices=("amber", "gromacs", "openmm"), action="append")
    assemble.set_defaults(action=_assemble)

    qc = actions.add_parser("qc", help="minimize and check a typed system with OpenMM")
    _assembly_args(qc)
    qc.add_argument("--scan", type=Path, action="append", default=[])
    qc.set_defaults(action=_qc)

    pipeline = actions.add_parser("pipeline", help="build and validate a simulation from a TOML workflow")
    pipeline.add_argument("settings", type=Path)
    pipeline.add_argument("--output-dir", type=Path, required=True)
    _execution_args(pipeline)
    pipeline.set_defaults(action=_pipeline)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    if not argv:
        parser.print_help()
        return 0
    if not argv[0].startswith("-") and argv[0].lower().removesuffix(".gz").endswith(_STRUCTURE_SUFFIXES):
        argv.insert(0, "show")
    args = parser.parse_args(argv)
    try:
        result = args.action(args)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        print(f"uniprotff: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    if args.command == "show" and not args.json:
        print(_show_text(result))
    elif args.command == "elements" and not args.json:
        print(coverage_text(result, detail=args.element is not None))
    elif args.command == "ncaa" and not args.json:
        print(ncaa_text(result, detail=args.code is not None))
    elif args.command == "params" and not args.json:
        print(_parameter_text(result, detail=args.id is not None))
    elif args.command == "build" and not args.json:
        print(_build_text(result))
    elif args.command == "simulate" and not args.json:
        print(_simulation_text(result))
    elif args.command == "config" and not args.json:
        from .external_tools import tool_report_text

        print(tool_report_text(result))
    elif args.command == "doctor" and not args.json:
        from .doctor import report_text

        print(report_text(result))
    elif args.command == "models" and not args.json:
        for model in result["models"]:
            print(f"{model['family']:<6} {model['status']}  {model.get('encoder', model['checkpoint'])}")
            for file in model["missing"] + model["changed"]:
                print(f"       {file}")
    elif args.command == "repair-gaps" and not args.json:
        print(f"Status       {result['status']}")
        print(f"Modeled      {result['modeled_gaps']} gap(s), {result['added_atoms']} new heavy atoms")
        print(f"Unresolved   {result['unresolved_internal_gaps']} internal gap(s)")
        if result["unobserved_chains"]:
            print(f"Unobserved   chains {', '.join(result['unobserved_chains'])}")
        pending = [gap for gap in result["gaps"] if gap.get("status") != "modeled"
                   and gap.get("reason") not in {"terminus", "entire_chain_unobserved"}]
        for gap in pending[:3]:
            location = f"{gap['label_asym_id']}:{gap['first_label_seq_id']}-{gap['last_label_seq_id']}"
            reason = gap.get("reason", gap.get("status", "unresolved")).replace("_", " ")
            print(f"Pending      {location}  {reason}")
        print(f"Preserved    {result['observed_rows_preserved']} deposited atom records")
        print(f"Structure    {result['prepared']}")
        print(f"Report       {result['report']}")
    elif args.command in {"energy-parity", "trajectory-qc"} and not args.json:
        print(f"Status       {result['status']}")
        if args.command == "trajectory-qc":
            if "runs" in result:
                print(f"Replicates   {len(result['runs'])}")
                if "observables" in result:
                    print(f"Observables  {len(result['observables'])}")
            else:
                execution = result["execution"]
                duration = f"  {execution['elapsed_ns']:g} ns" if "elapsed_ns" in execution else ""
                print(f"Production   {execution['status']}{duration}")
                print(f"Evidence     {result['evidence']['status']}")
                if sampling := result.get("sampling_precision"):
                    print(f"Sampling     {sampling['status']}")
        for reason in result.get("reasons", []):
            print(f"             {reason}")
        print(f"Report       {result['report']}")
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if result.get("passed", True) else 2
