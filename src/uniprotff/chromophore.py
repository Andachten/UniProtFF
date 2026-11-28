"""Recognition and rendering of deposited fluorescent-protein chromophores."""

from __future__ import annotations

from dataclasses import dataclass
from math import dist
from pathlib import Path


@dataclass(frozen=True)
class _Chromophore:
    name: str
    precursors: tuple[str, str, str]
    attachment_atoms: tuple[str, str]


_CHROMOPHORES = {
    "CRO": _Chromophore(
        "Mature GFP chromophore", ("THR", "TYR", "GLY"), ("N1", "C3"),
    ),
}

_CORE = "#169451"
_ELEMENTS = {"O": "#ce443a", "N": "#366dc4"}
_NEIGHBOR = "#74839e"
_LINK = "#b16a2a"
_INK = "#19293f"


def _identity(atom: dict) -> tuple[str, str, str]:
    return atom["chain"], atom["residue"], atom["resname"]


def find_chromophores(analysis: dict) -> list[dict]:
    """Describe recognized CCD components and their observed covalent attachments."""
    connections_by_residue = {}
    for connection in analysis.get("connections", ()):
        if connection["kind"] != "covalent":
            continue
        first, second = connection["atoms"]
        for local, partner in ((first, second), (second, first)):
            key = _identity(local)
            definition = _CHROMOPHORES.get(key[2])
            if definition is None or key == _identity(partner):
                continue
            connections_by_residue.setdefault(key, []).append({
                "chromophore_atom": local["atom"],
                "partner": dict(partner),
                "order": connection["order"],
                "distance_angstrom": connection["distance_angstrom"],
                "source": connection["source"],
                "confidence": connection["confidence"],
            })

    results = []
    for residue in analysis.get("residues", ()):
        chain, residue_id, code = key = _identity(residue)
        definition = _CHROMOPHORES.get(code)
        if definition is None:
            continue
        links = sorted(connections_by_residue.get(key, ()), key=lambda row: row["chromophore_atom"])
        attached = {row["chromophore_atom"] for row in links}
        missing = [atom for atom in definition.attachment_atoms if atom not in attached]
        results.append({
            "chain": chain,
            "residue": residue_id,
            "resname": code,
            "name": definition.name,
            "precursors": list(definition.precursors),
            "covalent_connections": links,
            "structure_evidence": {
                "component_dictionary": f"https://www.rcsb.org/ligand/{code}",
                "expected_peptide_attachment_atoms": list(definition.attachment_atoms),
                "unobserved_attachment_atoms": missing,
                "protonation": "undetermined_from_heavy_atom_structure",
            },
        })
    return results


def _select_chromophore(analysis: dict, chain: str | None, residue: str | None) -> dict:
    sites = [
        site for site in find_chromophores(analysis)
        if (chain is None or site["chain"] == chain) and (residue is None or site["residue"] == str(residue))
    ]
    if not sites:
        raise ValueError("no recognized fluorescent-protein chromophore at the requested site")
    if len(sites) > 1:
        addresses = ", ".join(f"{site['chain']}:{site['residue']}" for site in sites)
        raise ValueError(f"select a single chromophore site from {addresses}")
    return sites[0]


def _atom_records(model, active_labels: dict) -> dict:
    records = {}
    for chain in model:
        for residue in chain:
            identity = chain.name, str(residue.seqid), residue.name
            for atom in residue:
                if atom.altloc not in {"\0", " ", active_labels.get(identity)}:
                    continue
                key = (*identity, atom.name)
                prev = records.get(key)
                if prev is None or (atom.occ, atom.altloc == "\0") > (prev.occ, prev.altloc == "\0"):
                    records[key] = atom
    return records


def _attachment_bonds(site, records) -> list[tuple]:
    return [
        (records[(*_identity(site), row["chromophore_atom"])],
         records[(*_identity(row["partner"]), row["partner"]["atom"])])
        for row in site["covalent_connections"]
    ]


def _protein_traces(model, records, analysis) -> list:
    protein_residues = {
        _identity(residue) for residue in analysis["residues"]
        if residue["category"] in {"protein", "modified_amino_acid"}
    }
    traces = []
    for chain in model:
        trace = []
        for residue in chain:
            key = chain.name, str(residue.seqid), residue.name
            atom = records.get((*key, "CA"))
            if key not in protein_residues or atom is None:
                continue
            position = tuple(atom.pos)
            if trace and dist(trace[-1], position) > 4.7:
                traces.append(trace)
                trace = []
            trace.append(position)
        if trace:
            traces.append(trace)
    return traces


def _plot_bounds(axes, positions, *, pad, camera, zoom):
    bounds = [(min(axis) - pad, max(axis) + pad) for axis in zip(*positions, strict=True)]
    axes.set(xlim=bounds[0], ylim=bounds[1], zlim=bounds[2])
    axes.set_box_aspect([last - first for first, last in bounds], zoom=zoom)
    axes.view_init(*camera)
    axes.set_proj_type("ortho")
    axes.set_axis_off()


def _stick_plot(axes, bonds, atom_colors, *, line_width, marker_size):
    for first, second, color in bonds:
        axes.plot(*zip(tuple(first.pos), tuple(second.pos), strict=True), color=color,
                  linewidth=line_width, solid_capstyle="round", zorder=4)
    for atom, color in atom_colors:
        axes.scatter(*tuple(atom.pos), color=color, s=marker_size, linewidths=0.7,
                     edgecolors="white", depthshade=False, zorder=5)


def _sheet_traces(structure, model, records):
    traces = []
    for sheet in structure.sheets:
        for strand in sheet.strands:
            start, end = strand.start, strand.end
            if start.chain_name != end.chain_name:
                continue
            coords = []
            for chain in model:
                if chain.name != start.chain_name:
                    continue
                for residue in chain:
                    key = chain.name, str(residue.seqid), residue.name, "CA"
                    if start.res_id.seqid.num <= residue.seqid.num <= end.res_id.seqid.num and key in records:
                        coords.append(tuple(records[key].pos))
            if len(coords) > 1:
                traces.append(coords)
    return traces


def _camera_angles(normal, screen_axis, *, vertical=False):
    import numpy as np

    normal = normal / np.linalg.norm(normal)
    azimuth = np.arctan2(normal[1], normal[0])
    elevation = np.arctan2(normal[2], np.linalg.norm(normal[:2]))
    horizontal = [-np.sin(azimuth), np.cos(azimuth), 0.0]
    upward = np.cross(normal, horizontal)
    angle = np.arctan2(np.dot(screen_axis, upward), np.dot(screen_axis, horizontal))
    roll = np.pi / 2 - angle if vertical else -angle
    return tuple(np.degrees([elevation, azimuth, roll]))


def _render_png(output, structure, model, records, site, analysis, component):
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from mpl_toolkits.mplot3d import proj3d
    except ImportError as exc:
        raise ValueError("PNG rendering requires Matplotlib in the project environment") from exc
    import numpy as np

    key = _identity(site)
    chromophore = {
        identity[3]: atom for identity, atom in records.items()
        if identity[:3] == key and atom.element.atomic_number > 1
    }
    if not component or not component.bonds:
        raise ValueError(f"no bond dictionary for {site['resname']}; supply its CCD with --ccd")
    bonds = [(chromophore[a], chromophore[b], _CORE) for a, b, _ in component.bonds
             if a in chromophore and b in chromophore]
    if not bonds:
        raise ValueError("the deposited atom names do not match the chromophore bond dictionary")
    core_colors = [(atom, _ELEMENTS.get(atom.element.name, _CORE)) for atom in chromophore.values()]
    attachments = _attachment_bonds(site, records)
    local_bonds = bonds + [(first, second, _LINK) for first, second in attachments]
    local_colors = core_colors + [(second, _NEIGHBOR) for _, second in attachments]
    for row in site["covalent_connections"]:
        partner = row["partner"]
        anchor = records[(*_identity(partner), partner["atom"])]
        for name in {"C": ("O", "CA"), "N": ("CA",)}.get(partner["atom"], ()):
            neighbor = records.get((*_identity(partner), name))
            if neighbor is not None:
                local_bonds.append((anchor, neighbor, _NEIGHBOR))
                local_colors.append((neighbor, _NEIGHBOR))

    figure = Figure(figsize=(12, 6.5), dpi=175, facecolor="#f6f8fb")
    FigureCanvasAgg(figure)
    figure.text(0.05, 0.947, site["name"], fontsize=23, fontweight="bold", color=_INK)
    descriptor = structure.name or Path(analysis["source"]).stem
    resolution = f"  ·  {structure.resolution:.2f} Å" if structure.resolution > 0 else ""
    figure.text(0.051, 0.905, f"{descriptor.upper()}  ·  Deposited heavy-atom coordinates{resolution}",
                fontsize=11, color="#4d5c70")
    figure.text(0.055, 0.83, "Protein fold", fontsize=13, color=_INK, fontweight="bold")
    figure.text(0.53, 0.83, f"{site['resname']}  {site['chain']}:{site['residue']}",
                fontsize=13, color=_INK, fontweight="bold")
    whole = figure.add_axes((0.034, 0.13, 0.44, 0.66), projection="3d", computed_zorder=False)
    local = figure.add_axes((0.492, 0.13, 0.479, 0.66), projection="3d", computed_zorder=False)
    traces = _protein_traces(model, records, analysis)
    for trace in traces:
        whole.plot(*zip(*trace, strict=True), color="#9aaec5", alpha=0.71, linewidth=1.35)
    strands = _sheet_traces(structure, model, records)
    for trace in strands:
        whole.plot(*zip(*trace, strict=True), color="#617c9f", alpha=0.65, linewidth=3.25)

    whole_camera = (19, -63, 0)
    local_camera = (24, -118, 0)
    imidazolinone = ("C1", "N2", "CA2", "C2", "N3")
    planar_atoms = (*imidazolinone, "CB2", "CG2", "CD1", "CD2", "CE1", "CE2", "CZ", "OH")
    ring_center = None
    if all(name in chromophore for name in planar_atoms):
        points = np.asarray([tuple(chromophore[name].pos) for name in planar_atoms])
        ring_center = points[:len(imidazolinone)].mean(axis=0)
        _, _, basis = np.linalg.svd(points - points.mean(axis=0))
        normal = basis[-1]
        local_camera = _camera_angles(normal, points[-1] - ring_center)
        if strands:
            axes = np.asarray([np.subtract(strand[-1], strand[0]) for strand in strands])
            _, _, directions = np.linalg.svd(axes)
            barrel = directions[0]
            camera = normal - np.dot(normal, barrel) * barrel
            if np.linalg.norm(camera) > 1e-6:
                whole_camera = _camera_angles(camera, barrel, vertical=True)

    _stick_plot(whole, bonds, core_colors, line_width=2.1, marker_size=9)
    _plot_bounds(whole, [point for trace in traces for point in trace] or
                 [tuple(atom.pos) for atom in chromophore.values()], pad=1.0, camera=whole_camera, zoom=1.19)
    _stick_plot(local, local_bonds, local_colors, line_width=3.0, marker_size=48)
    _plot_bounds(local, [tuple(atom.pos) for atom, _ in local_colors], pad=1.25, camera=local_camera, zoom=1.17)

    oxygen = chromophore.get("OH")
    if oxygen is not None:
        x, y, _ = proj3d.proj_transform(*tuple(oxygen.pos), local.get_proj())
        local.annotate("Phenolic oxygen", xy=(x, y), xytext=(0.87, 0.91), textcoords="axes fraction", ha="center",
                       arrowprops={"arrowstyle": "-", "color": "#865048", "shrinkB": 5}, fontsize=9, color="#723329")
    if ring_center is not None:
        x, y, _ = proj3d.proj_transform(*ring_center, local.get_proj())
        local.annotate("Imidazolinone ring", xy=(x, y), xytext=(0.33, 0.91), textcoords="axes fraction", ha="center",
                       arrowprops={"arrowstyle": "-", "color": "#405d75", "shrinkB": 3}, fontsize=9, color=_INK)

    precursors = "–".join(name.title() for name in site["precursors"])
    figure.text(0.055, 0.115, f"Cα trace with {site['resname']} in green", fontsize=10, color="#4d5c70")
    figure.text(0.055, 0.077, f"Cyclized precursor  {precursors}", fontsize=10, color="#4d5c70")
    for index, row in enumerate(site["covalent_connections"][:2]):
        other = row["partner"]
        text = (f"{site['resname']} {row['chromophore_atom']} – {other['resname']} "
                f"{other['chain']}:{other['residue']} {other['atom']}   {row['distance_angstrom']:.2f} Å")
        figure.text(0.53, 0.115 - index * 0.038, text, fontsize=10, color="#805122")
    figure.savefig(output, facecolor=figure.get_facecolor())


def _pdb_selection(site):
    return {"chain": site["chain"], "resi": site["residue"], "resn": site["resname"]}


def _xyz(atom):
    return dict(zip(("x", "y", "z"), tuple(atom.pos), strict=True))


def _render_html(output, structure, model_number, site, records, active_labels):
    try:
        import py3Dmol
    except ImportError as exc:
        raise ValueError("HTML rendering requires py3Dmol in the project environment") from exc

    model_copy = structure.clone()
    for index in reversed(range(len(model_copy))):
        if index != model_number - 1:
            del model_copy[index]
    for chain in model_copy[0]:
        for residue in chain:
            active = active_labels.get((chain.name, str(residue.seqid), residue.name))
            for index in reversed(range(len(residue))):
                atom = residue[index]
                if atom.altloc not in {"\0", " ", active}:
                    del residue[index]
                else:
                    atom.altloc = "\0"
    pdb = model_copy.make_pdb_string()
    for value in (pdb, site["chain"], site["residue"]):
        if "</script" in value.lower():
            raise ValueError("structure contains text that cannot be embedded in an HTML molecular viewer")
    view = py3Dmol.view(width=1040, height=500, viewergrid=(1, 2), linked=False)
    left, right = (0, 0), (0, 1)
    core = _pdb_selection(site)
    partners = [_pdb_selection(row["partner"]) for row in site["covalent_connections"]]
    style = {"stick": {"colorscheme": "greenCarbon", "radius": 0.20}}
    view.addModel(pdb, "pdb")
    view.setBackgroundColor("#f6f8fb")
    view.setStyle({"or": [{"hetflag": False}, {"resn": "MSE"}]},
                  {"cartoon": {"color": "#7a93b1", "opacity": 0.73}}, viewer=left)
    for panel in (left, right):
        view.setStyle(core, style, viewer=panel)
    for partner in partners:
        view.setStyle(partner, {"stick": {"colorscheme": "greyCarbon", "radius": 0.13}}, viewer=right)
    for first, second in _attachment_bonds(site, records):
        view.addCylinder({"start": _xyz(first), "end": _xyz(second), "radius": 0.14,
                          "color": _LINK}, viewer=right)
    view.zoomTo({"not": {"resn": "HOH"}}, viewer=left)
    view.zoomTo({"or": [core, *partners]}, viewer=right)
    view.addLabel("Protein fold", {"useScreen": True, "position": {"x": 15, "y": 10, "z": 0},
                                    "fontColor": _INK, "backgroundOpacity": 0}, viewer=left)
    view.addLabel(f"{site['resname']} {site['chain']}:{site['residue']}",
                  {"useScreen": True, "position": {"x": 15, "y": 10, "z": 0},
                   "fontColor": _INK, "backgroundOpacity": 0}, viewer=right)
    view.write_html(str(output), fullpage=True)


def render_chromophore(path: Path, output: Path, *, model_number: int = 1, chain: str | None = None,
                       residue: str | None = None, ccd_path: Path | None = None,
                       analysis: dict | None = None) -> dict:
    """Write the experimental structure and its chromophore as PNG or interactive HTML."""
    from .chemistry import analyze_structure
    from .components import ComponentLibrary
    from .structures import _read_model

    path, output = Path(path), Path(output)
    file_type = output.suffix.lower()
    if file_type not in {".png", ".html"}:
        raise ValueError("chromophore output must use .png or .html")
    if output.resolve() == path.resolve():
        raise ValueError("chromophore output cannot overwrite the structure input")
    if analysis is None:
        analysis = analyze_structure(path, model_number, ccd_path=ccd_path)
    elif analysis["model"] != model_number or Path(analysis["source"]).resolve() != path.resolve():
        raise ValueError("analysis must describe the selected structure and model")
    site = _select_chromophore(analysis, chain, residue)
    structure, model = _read_model(path, model_number)
    active_labels = {_identity(entry): entry["active_altloc"] for entry in analysis["residues"]}
    records = _atom_records(model, active_labels)
    output.parent.mkdir(parents=True, exist_ok=True)
    if file_type == ".png":
        component = ComponentLibrary(path, ccd_path).lookup(site["resname"])
        _render_png(output, structure, model, records, site, analysis, component)
    else:
        _render_html(output, structure, model_number, site, records, active_labels)
    return {
        **site, "path": str(output.resolve()), "format": file_type[1:],
        "source": str(path.resolve()), "model": model_number, "geometry": "deposited_heavy_atom_coordinates",
    }
