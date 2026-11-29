"""Preserve the stereocenters of the canonical deposited L-amino acid sequence."""

import numpy as np
from scipy.spatial.transform import Rotation


MIN_VOLUME = 1.0  # angstrom³
# The N–CA–C–CB ordering has positive volume for the standard L templates.
_ALPHA = ("N", "CA", "C", "CB")
_BETA = {"ILE": ("CA", "CB", "CG1", "CG2"), "THR": ("CA", "CB", "OG1", "CG2")}


def centers(name):
    if name != "GLY":
        yield _ALPHA, 1
    if name in _BETA:
        yield _BETA[name], 1


def signed_volume(points):
    a, center, b, c = points
    return float(np.dot(np.cross(a - center, b - center), c - center))


def orient_alpha_sidechain(atoms):
    """Rotate a misoriented sidechain as a rigid body around Cα."""
    points = {name: xyz for name, _, xyz in atoms}
    if "CB" not in points or signed_volume([points[key] for key in _ALPHA]) > 0:
        return atoms
    ca = points["CA"]
    normal = np.cross(points["N"] - ca, points["C"] - ca)
    magnitude = np.linalg.norm(normal)
    if magnitude < 1e-5:
        raise ValueError("degenerate N–Cα–C plane for side-chain placement")
    normal /= magnitude
    beta = points["CB"] - ca
    reflected = beta - 2 * np.dot(beta, normal) * normal
    rotation, _ = Rotation.align_vectors(reflected[None], beta[None])
    return [(name, element, ca + rotation.apply(xyz - ca) if name not in {"N", "CA", "C", "O"} else xyz)
            for name, element, xyz in atoms]


def check_stereochemistry(atoms, slots):
    volumes, errors = [], []
    for residue, slot in zip(atoms, slots, strict=True):
        points = {name: xyz for name, _, xyz in residue}
        for names, sign in centers(slot.name):
            volume = sign * signed_volume([points[atom] for atom in names])
            if np.isfinite(volume):
                volumes.append(volume)
            if not np.isfinite(volume) or volume < MIN_VOLUME:
                errors.append({"label_seq_id": slot.label, "resname": slot.name, "center": names[1],
                               "signed_volume_angstrom3": volume if np.isfinite(volume) else None})
    return {"passed": not errors, "centers_checked": len(volumes),
            "minimum_signed_volume_angstrom3": min(volumes, default=None), "failed_centers": errors}
