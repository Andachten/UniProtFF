"""Deposited heparin/heparan sugar identities and native force-field templates."""

from dataclasses import dataclass

import numpy as np
from openmm import unit


@dataclass(frozen=True)
class Sulfation:
    kind: str
    anchor: str
    sulfur: str
    oxygens: tuple[str, str, str]
    patch: str


@dataclass(frozen=True)
class Sugar:
    template: str
    glycam_stem: str
    anomer_sign: int
    c5_sign: int
    aliases: dict[str, str]
    sulfations: tuple[Sulfation, ...] = ()


_URONATE_OXYGENS = {"O6A": "O61", "O6B": "O62"}

# The ordered stereocenters and sulfur attachment atoms are from the wwPDB CCD.
SULFATED_SUGARS = {
    "SGN": Sugar("AGLC", "YA", -1, 1, {
        "N2": "N", "S1": "S2", "O1S": "OS22", "O2S": "OS23", "O3S": "OS24",
        "S2": "S6", "O4S": "OS62", "O5S": "OS63", "O6S": "OS64",
    }, (
        Sulfation("N-sulfation", "N2", "S1", ("O1S", "O2S", "O3S"), "SUFMB"),
        Sulfation("6-O-sulfation", "O6", "S2", ("O4S", "O5S", "O6S"), "6TSUF"),
    )),
    "IDS": Sugar("AIDOA", "uA", 1, -1, {
        **_URONATE_OXYGENS, "S": "S2", "O1S": "OS22", "O2S": "OS23", "O3S": "OS24",
    }, (Sulfation("2-O-sulfation", "O2", "S", ("O1S", "O2S", "O3S"), "2ASUF"),)),
}

GAG_SUGARS = {
    **SULFATED_SUGARS,
    "BDP": Sugar("BGLCA", "ZB", 1, 1, _URONATE_OXYGENS),
    "GCU": Sugar("AGLCA", "ZA", -1, 1, _URONATE_OXYGENS),
    "NAG": Sugar("BGLCNA", "YB", 1, 1, {}),
    "NDG": Sugar("AGLCNA", "YA", -1, 1, {}),
}


def validate_gag_geometry(topology, positions, links):
    """Check chirality and the sulfate sites against the observed heavy atoms."""
    xyz = np.asarray(positions.value_in_unit(unit.angstrom))
    donors = {link.donor.residue.index: link.acceptor.index for link in links}
    if len(donors) != len(links):
        raise ValueError("a sulfated glycan residue has multiple deposited anomeric bonds")
    acceptors = {link.acceptor.index for link in links}
    modifications = []
    for residue in topology.residues():
        sugar = GAG_SUGARS.get(residue.name)
        if sugar is None:
            continue
        residue_number = f"{residue.id}{residue.insertionCode.strip()}"
        site = f"{residue.chain.id or '_'}:{residue_number}:{residue.name}"
        atoms = {atom.name: atom for atom in residue.atoms()}
        indices = {name: atom.index for name, atom in atoms.items()}
        external_oxygen = donors.get(residue.index, indices.get("O1"))
        if external_oxygen is None:
            raise ValueError(f"missing anomeric oxygen or deposited linkage at {site}")
        indices["anomeric_oxygen"] = external_oxygen
        centers = (
            ("C1", "O5", "C2", "anomeric_oxygen", sugar.anomer_sign),
            ("C2", "C1", "C3", "N2" if "N2" in atoms else "O2", -1),
            ("C3", "C2", "C4", "O3", 1),
            ("C4", "C3", "C5", "O4", -1),
            ("C5", "C4", "O5", "C6", sugar.c5_sign),
        )
        for center, first, second, third, sign in centers:
            needed = (center, first, second, third)
            if absent := [name for name in needed if name not in indices]:
                raise ValueError(f"incomplete stereochemical evidence at {site}/{center}: missing {', '.join(absent)}")
            vectors = xyz[[indices[first], indices[second], indices[third]]] - xyz[indices[center]]
            lengths = np.linalg.norm(vectors, axis=1)
            if np.min(lengths) < 1e-4 or sign * np.linalg.det(vectors / lengths[:, None]) < 0.2:
                raise ValueError(f"deposited geometry conflicts with the {residue.name} CCD stereochemistry at {site}/{center}")
        for modification in sugar.sulfations:
            anchor, sulfur = atoms.get(modification.anchor), atoms.get(modification.sulfur)
            if anchor is None or sulfur is None:
                raise ValueError(f"missing atoms at {site} ({modification.kind})")
            if anchor.index in acceptors:
                raise ValueError(f"a glycosidic bond overlaps the deposited {modification.kind} at {site}")
            oxygens = [atoms.get(name) for name in modification.oxygens]
            if any(oxygen is None or getattr(oxygen.element, "atomic_number", 0) != 8 for oxygen in oxygens):
                raise ValueError(f"missing or invalid terminal sulfate oxygen at {site}")
            if getattr(sulfur.element, "atomic_number", 0) != 16 or getattr(anchor.element, "atomic_number", 0) != (
                7 if anchor.name == "N2" else 8
            ):
                raise ValueError(f"unexpected element in the deposited {modification.kind} at {site}")
            for neighbor in (anchor, *oxygens):
                length = np.linalg.norm(xyz[neighbor.index] - xyz[sulfur.index])
                if not 1.25 < length < 1.95:
                    raise ValueError(
                        f"invalid deposited {modification.kind} bond {neighbor.name}–{sulfur.name} "
                        f"at {site}: {length:.3f} Å"
                    )
            modifications.append((anchor, sulfur, modification))
    return modifications
