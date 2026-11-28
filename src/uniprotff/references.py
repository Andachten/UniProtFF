"""Read native CHARMM/CGenFF reference parameters with ParmEd."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from math import isclose, isfinite
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree

from parmed.charmm import CharmmParameterSet
from parmed.exceptions import CharmmError, ParameterError
from parmed.openmm import OpenMMParameterSet

_RMIN_TO_SIGMA = 2 ** (-1 / 6)
_KCAL_TO_KJ = 4.184


def _files_and_parameters(
    files: Sequence[str | Path] | str | Path,
) -> tuple[tuple[Path, ...], CharmmParameterSet]:
    if isinstance(files, (str, Path)):
        files = (files,)
    paths = tuple(dict.fromkeys(Path(file).expanduser().resolve(strict=True) for file in files))
    if not paths or any(not path.is_file() or path.suffix.casefold() not in {".rtf", ".prm", ".str"} for path in paths):
        raise ValueError("CGenFF references need CHARMM .rtf, .prm and/or .str files")
    params = CharmmParameterSet()
    readers = (
        (".rtf", params.read_topology_file),
        (".prm", params.read_parameter_file),
        (".str", params.read_stream_file),
    )
    for extension, read in readers:
        for path in paths:
            if path.suffix.casefold() == extension:
                try:
                    read(str(path))
                except (CharmmError, ParameterError, RuntimeError) as exc:
                    raise ValueError(f"cannot read native CHARMM reference {path}: {exc}") from exc
    if params.combining_rule != "lorentz":
        raise ValueError("CHARMM36m/CGenFF reference uses an incompatible Lennard-Jones combining rule")
    return paths, params


def _provenance(paths: tuple[Path, ...]) -> list[dict[str, str]]:
    sources = []
    for path in paths:
        with path.open("rb") as handle:
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        sources.append({"path": str(path), "sha256": checksum})
    return sources


def _lj_values(sigma: float, epsilon: float, label: str) -> tuple[float, float]:
    sigma, epsilon = float(sigma), abs(float(epsilon))
    if (
        not isfinite(sigma) or not isfinite(epsilon) or sigma < 0
        or (sigma == 0 and epsilon > 0)
    ):
        raise ValueError(f"{label} has invalid Lennard-Jones parameters")
    return sigma, epsilon


def _atom_lj(params: CharmmParameterSet, type_name: str) -> dict[str, float]:
    atom_type = params.atom_types.get(type_name)
    if atom_type is None or atom_type.rmin is None or atom_type.epsilon is None:
        raise ValueError(f"CGenFF type {type_name!r} needs the native reference NONBONDED parameters")
    sigma, epsilon = _lj_values(atom_type.sigma, atom_type.epsilon, type_name)
    sigma14, epsilon14 = _lj_values(atom_type.sigma_14, atom_type.epsilon_14, type_name)
    return {
        "sigma_angstrom": sigma,
        "epsilon_kcal_mol": epsilon,
        "sigma_14_angstrom": sigma14,
        "epsilon_14_kcal_mol": epsilon14,
    }


def _pair_rows(params: CharmmParameterSet, selected: set[str]) -> list[dict]:
    rows = []
    for names, (epsilon, rmin) in sorted(params.nbfix_types.items()):
        if not selected.intersection(names):
            continue
        first, second = names
        records = [
            params.atom_types[name].nbfix[other]
            for name, other in [(first, second), (second, first)]
            if name in params.atom_types and other in params.atom_types[name].nbfix
        ]
        if not records:
            raise ValueError(f"native NBFIX for {first}/{second} needs both atom type definitions")
        if any(record != records[0] for record in records[1:]) or records[0][:2] != (rmin, epsilon):
            raise ValueError(f"native NBFIX definitions disagree for {first}/{second}")
        sigma, epsilon = _lj_values(rmin * _RMIN_TO_SIGMA, epsilon, f"NBFIX {first}/{second}")
        sigma14, epsilon14 = _lj_values(
            records[0][2] * _RMIN_TO_SIGMA, records[0][3], f"1–4 NBFIX {first}/{second}"
        )
        rows.append({
            "types": [first, second],
            "sigma_angstrom": sigma,
            "epsilon_kcal_mol": epsilon,
            "sigma_14_angstrom": sigma14,
            "epsilon_14_kcal_mol": epsilon14,
            "source": "native CHARMM NBFIX",
        })
    return rows


def _name(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty CHARMM name")
    return value.strip().upper()


def _atom_index(value) -> int:
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("atom_templates keys must be zero-based nonnegative QM atom indices")
    return int(value)


def read_cgenff_reference(
    files: Sequence[str | Path] | str | Path,
    *,
    atom_templates: Mapping[str | int, Sequence[str]],
) -> dict:
    """Resolve explicitly identified QM atoms to native residue template charges and LJ.

    Each mapping value contains exactly the residue name and template atom name.
    Pair overrides include both ordinary and effective 1–4 NBFIX values, even
    when a partner class appears only in the environment of this cluster.
    """
    paths, params = _files_and_parameters(files)
    if not isinstance(atom_templates, Mapping) or not atom_templates:
        raise ValueError("atom_templates must map QM indices to CHARMM residue and atom names")
    atoms = {}
    for key, identity in atom_templates.items():
        index = _atom_index(key)
        if index in atoms:
            raise ValueError(f"duplicate QM atom index in native reference: {index}")
        if isinstance(identity, (str, bytes)) or not isinstance(identity, Sequence) or len(identity) != 2:
            raise ValueError("each atom_templates value must be [template residue, template atom]")
        resname, atom_name = (_name(value, "template identity") for value in identity)
        template = params.residues.get(resname)
        if template is None:
            raise ValueError(f"CHARMM residue template {resname!r} is absent from the supplied references")
        matches = [atom for atom in template.atoms if atom.name.upper() == atom_name]
        if len(matches) != 1:
            raise ValueError(f"CHARMM template {resname!r} does not uniquely define atom {atom_name!r}")
        atom = matches[0]
        type_name = str(atom.type)
        charge = float(atom.charge)
        if not isfinite(charge):
            raise ValueError(f"CHARMM template atom {resname}/{atom_name} has an invalid charge")
        atoms[index] = {
            "atom": index,
            "type": type_name,
            "charge_e": charge,
            "template_residue": resname,
            "template_atom": atom_name,
            **_atom_lj(params, type_name),
            "source": f"native CHARMM template {resname}/{atom_name}",
        }
    pairs = _pair_rows(params, {atom["type"] for atom in atoms.values()})
    return {
        "schema_version": 1,
        "forcefield": "charmm36m",
        "water_model": "charmm-tip3p",
        "source": "native CHARMM/CGenFF reference",
        "source_files": _provenance(paths),
        "nonbonded": [atoms[index] for index in sorted(atoms)],
        "nbfix": pairs,
    }


def _same_lj(
    first: tuple[float, float],
    second: tuple[float, float],
) -> bool:
    sigma, epsilon = first
    sigma_other, epsilon_other = second
    return isclose(epsilon, epsilon_other, abs_tol=1e-12, rel_tol=1e-8) and (
        (epsilon == 0 and epsilon_other == 0)
        or isclose(sigma, sigma_other, abs_tol=1e-10, rel_tol=1e-8)
    )


def _coefficients(entry: ElementTree.Element, suffix: str = "") -> tuple[float, float]:
    return (
        10 * float(entry.get(f"sigma{suffix}", entry.get("sigma"))),
        float(entry.get(f"epsilon{suffix}", entry.get("epsilon"))) / _KCAL_TO_KJ,
    )


def _check_xml(
    path: Path,
    native_atoms: dict[str, dict[str, tuple[str, float]]],
    native_lj: dict[str, dict[str, float]],
    pairs: list[dict],
) -> None:
    tree = ElementTree.parse(path)
    residues = {entry.attrib["name"]: entry for entry in tree.findall("./Residues/Residue")}
    if native_atoms.keys() != residues.keys():
        raise ValueError(f"ParmEd XML lost CHARMM residue templates {sorted(native_atoms.keys() - residues.keys())}")
    classes = {entry.attrib["name"]: entry.attrib["class"] for entry in tree.findall("./AtomTypes/Type")}
    for name, native in native_atoms.items():
        serialized = {entry.attrib["name"]: entry for entry in residues[name].findall("./Atom")}
        if native.keys() != serialized.keys() or any(
            classes.get(serialized[atom_name].get("type")) != atom_type
            or not isclose(float(serialized[atom_name].get("charge", "nan")), charge, abs_tol=1e-10)
            for atom_name, (atom_type, charge) in native.items()
        ):
            raise ValueError(f"ParmEd XML did not retain native atom names, charges and classes for {name}")
    atoms = {entry.attrib["class"]: entry for entry in tree.findall("./LennardJonesForce/Atom")}
    for type_name, native in native_lj.items():
        if type_name not in atoms or not all(
            _same_lj(
                (native[f"sigma{field}_angstrom"], native[f"epsilon{field}_kcal_mol"]),
                _coefficients(atoms[type_name], attribute),
            )
            for field, attribute in [("", ""), ("_14", "14")]
        ):
            raise ValueError(f"ParmEd XML did not preserve ordinary and 1–4 LJ in CHARMM class {type_name}")
    emitted = {
        tuple(sorted((entry.attrib["class1"], entry.attrib["class2"]))): entry
        for entry in tree.findall("./LennardJonesForce/NBFixPair")
    }
    for pair in pairs:
        key = tuple(pair["types"])
        if key not in emitted or not _same_lj(
            (pair["sigma_angstrom"], pair["epsilon_kcal_mol"]), _coefficients(emitted[key])
        ):
            raise ValueError(f"ParmEd XML did not preserve NBFIX for {'/'.join(key)}")


def write_cgenff_openmm_xml(
    files: Sequence[str | Path] | str | Path,
    destination: str | Path,
    *,
    residue_names: Sequence[str] | None = None,
    parent_classes: Sequence[str] = (),
    scope_to_parent: bool = False,
    include_patches: bool = True,
) -> dict:
    """Write scoped OpenMM ffxml with validated ordinary, atom-14 and pair LJ values.

    parent_classes declares additional CHARMM classes supplied by the ForceField
    loaded alongside this XML, for NBFIX pairs with one external partner.
    scope_to_parent excludes and records pairs with a partner absent from both
    the selected templates and the declared parent classes. Set include_patches
    to False for self-contained templates without CHARMM patch dependencies.
    """
    paths, params = _files_and_parameters(files)
    if residue_names is not None and isinstance(residue_names, (str, bytes)):
        raise ValueError("residue_names must be a sequence of CHARMM residue names")
    if isinstance(parent_classes, (str, bytes)):
        raise ValueError("parent_classes must be a sequence of CHARMM class names")
    selected = (
        {_name(name, "residue name") for name in residue_names}
        if residue_names is not None else set(params.residues)
    )
    if not selected or selected - params.residues.keys():
        raise ValueError(f"select named native residue templates available in the parameter set: {sorted(selected)}")
    types = {str(atom.type) for name in selected for atom in params.residues[name].atoms}
    native_lj = {type_name: _atom_lj(params, type_name) for type_name in sorted(types)}
    native_atoms = {
        name: {atom.name: (str(atom.type), float(atom.charge)) for atom in params.residues[name].atoms}
        for name in sorted(selected)
    }
    parent = {_name(name, "parent class") for name in parent_classes}
    pairs = _pair_rows(params, types)
    missing = {name for pair in pairs for name in pair["types"]} - types - parent
    if missing and not scope_to_parent:
        raise ValueError(f"NBFIX needs these atom classes in the parent OpenMM force field: {sorted(missing)}")
    omitted = [pair for pair in pairs if missing.intersection(pair["types"])]
    pairs = [pair for pair in pairs if not missing.intersection(pair["types"])]
    missing_classes = {name for pair in pairs for name in pair["types"]} - types
    exported_pairs = {tuple(sorted(pair["types"])) for pair in pairs}
    for pair in pairs:
        if not _same_lj(
            (pair["sigma_angstrom"], pair["epsilon_kcal_mol"]),
            (pair["sigma_14_angstrom"], pair["epsilon_14_kcal_mol"]),
        ):
            raise ValueError(
                f"OpenMM ffxml cannot represent distinct pair 1–4 NBFIX for {'/'.join(pair['types'])}. "
                "Use the native indexed reference for this pair."
            )
    params.residues = type(params.residues)(
        (name, residue) for name, residue in params.residues.items() if name in selected
    )
    params.nbfix_types = type(params.nbfix_types)(
        (types_pair, values) for types_pair, values in params.nbfix_types.items()
        if tuple(sorted(types_pair)) in exported_pairs
    )
    if not include_patches:
        params.patches.clear()
    openmm_params = OpenMMParameterSet.from_parameterset(params, unique_atom_types=True)
    output = Path(destination).expanduser().resolve()
    if output in paths:
        raise ValueError("CGenFF XML output path would overwrite a native reference file")
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.stem}-", suffix=".xml", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        openmm_params.write(str(temporary), separate_ljforce=True, write_unused=False, skip_duplicates=False)
        _check_xml(temporary, native_atoms, native_lj, pairs)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(output),
        "residue_names": sorted(selected),
        "source_files": _provenance(paths),
        "required_parent_classes": sorted(missing_classes),
        "nbfix": pairs,
        "out_of_scope_nbfix": omitted,
    }
