"""Chemical identities for the curated native CHARMM Feb26 peptide templates."""

from __future__ import annotations

from dataclasses import dataclass


D_AMINO_STREAM = "toppar_all36_prot_c36m_d_aminoacids.str"
MODIFIED_STREAM = "toppar_all36_prot_modify_res.str"


@dataclass(frozen=True)
class Stereocenter:
    atom: str
    neighbors: tuple[str, str, str]
    cip: str
    sign: int


@dataclass(frozen=True)
class NativeResidue:
    parent: str
    template: str
    topology_source: str
    charge_e: int
    stereocenters: tuple[Stereocenter, ...] = ()
    aliases: tuple[tuple[str, str], ...] = ()
    chemical_state: str = "standard native peptide state"
    cmap_count: int = 1


def _alpha(cip, sign):
    return Stereocenter("CA", ("N", "C", "CB"), cip, sign)


_D_ROWS = (
    ("DAL", "ALA", "DALA", 0),
    ("DAR", "ARG", "DARG", 1),
    ("DSG", "ASN", "DASN", 0),
    ("DAS", "ASP", "DASP", -1),
    ("DCY", "CYS", "DCYS", 0),
    ("DGN", "GLN", "DGLN", 0),
    ("DGL", "GLU", "DGLU", -1),
    ("DHI", "HIS", "DHSP", 1),
    ("DIL", "ILE", "DILE", 0),
    ("DLE", "LEU", "DLEU", 0),
    ("DLY", "LYS", "DLYS", 1),
    ("MED", "MET", "DMET", 0),
    ("DPN", "PHE", "DPHE", 0),
    ("DPR", "PRO", "DPRO", 0),
    ("DSN", "SER", "DSER", 0),
    ("DTH", "THR", "DTHR", 0),
    ("DTR", "TRP", "DTRP", 0),
    ("DTY", "TYR", "DTYR", 0),
    ("DVA", "VAL", "DVAL", 0),
)
_D_SECONDARY = {
    "DIL": (Stereocenter("CB", ("CA", "CG1", "CG2"), "R", -1),),
    "DTH": (Stereocenter("CB", ("CA", "OG1", "CG2"), "S", -1),),
}
_D_STATES = {
    "DAR": "guanidinium",
    "DAS": "carboxylate",
    "DCY": "thiol",
    "DGL": "carboxylate",
    "DHI": "imidazolium from CCD with resolved neutral variants for explicitly named ring hydrogen",
    "DLY": "side-chain ammonium",
}


def _modified(parent, template, charge, *, centers=(), aliases=(), state="standard native peptide state",
              alpha="S", cmap_count=1):
    return NativeResidue(parent, template, MODIFIED_STREAM, charge,
                         ((_alpha(alpha, 1),) if alpha else ()) + centers, aliases, state, cmap_count)


NATIVE_RESIDUES = {
    code: NativeResidue(
        parent, template, D_AMINO_STREAM, charge,
        (_alpha("S" if code == "DCY" else "R", -1),) + _D_SECONDARY.get(code, ()),
        (("CD1", "CD"),) if code == "DIL" else (),
        _D_STATES.get(code, "standard native peptide state"),
    )
    for code, parent, template, charge in _D_ROWS
}
NATIVE_RESIDUES.update({
    "ALY": _modified("LYS", "ALY", 0, state="Nε-acetyl amide"),
    "HYP": _modified("PRO", "HYP", 0, state="trans-4-hydroxy-L-proline",
                     centers=(Stereocenter("CG", ("CB", "CD", "OD1"), "R", 1),),
                     aliases=(("OD1", "OE"),)),
    "HZP": _modified("PRO", "HZP", 0, state="cis-4-hydroxy-L-proline",
                     centers=(Stereocenter("CG", ("CB", "CD", "OD1"), "S", -1),),
                     aliases=(("OD1", "OG"),), cmap_count=0),
    "NLE": _modified("LEU", "NLE", 0),
    "MLZ": _modified("LYS", "MLZ", 1, state="Nε-methyl side-chain ammonium"),
    "MLY": _modified("LYS", "MLY", 1, state="Nε,Nε-dimethyl side-chain ammonium"),
    "M3L": _modified("LYS", "M3L", 1, state="Nε trimethyl quaternary ammonium"),
    "ORN": _modified("ALA", "ORN", 1, state="side-chain ammonium"),
    "F2F": _modified("PHE", "F2F", 0, aliases=(("CD1", "CD2"), ("CD2", "CD1"),
                                               ("CE1", "CE2"), ("CE2", "CE1"),
                                               ("F1", "FZ"), ("F2", "FE1"),
                                               ("HD1", "HD2"), ("HD2", "HD1"), ("HE1", "HE2"))),
    "OCS": _modified("CYS", "OCS", -1, alpha="R", state="cysteate"),
    "SMC": _modified("CYS", "SMC", 0, alpha="R", state="S-methyl thioether"),
})


_DHI_VARIANTS = {
    frozenset({"HD1"}): ("DHSD", 0, "observed ND1 proton"),
    frozenset({"HE2"}): ("DHSE", 0, "observed NE2 proton"),
    frozenset({"HD1", "HE2"}): ("DHSP", 1, "two observed imidazolium protons"),
    frozenset(): ("DHSP", 1, "ionized CCD DHI default"),
}


def resolve_native_residue(code, atom_names):
    definition = NATIVE_RESIDUES[code]
    if code == "DHI":
        template, charge, evidence = _DHI_VARIANTS[frozenset(atom_names) & {"HD1", "HE2"}]
        return definition, template, charge, evidence
    return definition, definition.template, definition.charge_e, definition.chemical_state


def native_charmm_residue_catalog():
    """Return the curated CHARMM36m mappings and their exact chemical domain by CCD ID."""
    return {
        code: {
            "parent": residue.parent,
            "native_residue": residue.template,
            "patches": [],
            "charge_e": residue.charge_e,
            "chemical_state": residue.chemical_state,
            "stereocenters": [
                {"atom": center.atom, "ccd_cip": center.cip,
                 "ordered_neighbors": list(center.neighbors), "signed_volume_sign": center.sign}
                for center in residue.stereocenters
            ],
            "ccd_url": f"https://files.rcsb.org/ligands/download/{code}.cif",
            "topology_sources": ["top_all36_prot.rtf", "par_all36m_prot.prm", "toppar_water_ions.str",
                                 f"stream/prot/{residue.topology_source}"] + (
                ["top_all36_cgenff.rtf", "par_all36_cgenff.prm"] if residue.topology_source == MODIFIED_STREAM else []
            ),
            "supported_placement": "internal peptide",
            "residue_backbone_cmap_terms": residue.cmap_count,
            "atom_aliases": dict(residue.aliases),
            **({"variants": [
                {"native_residue": template, "charge_e": charge, "observed_ring_hydrogens": sorted(names)}
                for names, (template, charge, _) in _DHI_VARIANTS.items() if names
            ]} if code == "DHI" else {}),
        }
        for code, residue in sorted(NATIVE_RESIDUES.items())
    }
