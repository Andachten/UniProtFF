"""Close a proposed peptide between fixed flanks and screen its geometry."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree
import torch


_BOND_LIMIT = 0.12  # angstroms
_ANGLE_LIMIT = 31.0  # degrees
_OMEGA_LIMIT = 38.0  # degrees from trans
_CLASH_LIMIT = 1.80  # angstroms; severe heavy-atom overlaps
_BACKBONE_NAMES = ("N", "CA", "C", "O")
_LEFT_12_13 = {("N", "C"), ("N", "CA"), ("N", "O"), ("CA", "C")}
_RIGHT_12_13 = {("C", "N"), ("C", "CA"), ("CA", "N"), ("O", "N")}


def _peptide_terms(length):
    bonds, angles, omegas = [], [], []
    for i in range(1, length + 1):
        n, ca, c, o = (4 * i + j for j in range(4))
        bonds.extend(((n, ca, 1.458), (ca, c, 1.525), (c, o, 1.231)))
        angles.extend(((n, ca, c, 111.2), (ca, c, o, 120.8)))
    for i in range(length + 1):
        ca, c, o, next_n, next_ca = (4 * i + j for j in range(1, 6))
        bonds.append((c, next_n, 1.329))
        angles.extend(((ca, c, next_n, 116.2), (o, c, next_n, 123.0), (c, next_n, next_ca, 121.7)))
        omegas.append((ca, c, next_n, next_ca))
    return bonds, angles, omegas


def _external_mask(atoms, other_atoms, left, right):
    keep = np.ones((len(atoms), len(other_atoms)), dtype=bool)
    for j, (chain, label, name, _) in enumerate(other_atoms):
        if (chain, label) == left:
            for i, (residue, atom, _) in enumerate(atoms):
                keep[i, j] = residue != 0 or (atom, name) not in _LEFT_12_13
        if (chain, label) == right:
            last = atoms[-1][0]
            for i, (residue, atom, _) in enumerate(atoms):
                keep[i, j] = residue != last or (atom, name) not in _RIGHT_12_13
    return keep


def _internal_pairs(atoms):
    """Cross-residue nonbonded pairs, with standard peptide 1–2/1–3 exclusions."""
    pairs = []
    for i, (residue, name, element) in enumerate(atoms):
        for j in range(i + 1, len(atoms)):
            later, next_name, next_element = atoms[j]
            if later == residue or (later == residue + 1 and (name, next_name) in _RIGHT_12_13):
                continue
            pairs.append((i, j))
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


def _radii(elements):
    radii = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "F": 1.47}
    return np.array([radii.get(element.upper(), 1.55) for element in elements], dtype=np.float64)


def project_backbones(samples, left, right, environment, identities, gap):
    """Refine only the newly proposed coordinates of a batch of backbone samples."""
    length = gap.stop - gap.start
    fixed_left, fixed_right = (torch.as_tensor(x, dtype=torch.float64).expand(len(samples), -1, -1)
                               for x in (left, right))
    reference = torch.as_tensor(samples.reshape(len(samples), -1, 3), dtype=torch.float64)
    position = reference.clone().requires_grad_(True)
    generated = [(i, name, name[0]) for i in range(length) for name in _BACKBONE_NAMES]
    flank_left, flank_right = (gap.chain, str(gap.start)), (gap.chain, str(gap.stop + 1))
    environment = np.asarray(environment, dtype=np.float64).reshape(-1, 3)
    if len(environment):
        distance, _ = cKDTree(samples.reshape(-1, 3)).query(environment)
        near = np.argsort(distance[distance < 5.5])[:480]
        selected = np.flatnonzero(distance < 5.5)[near]
    else:
        selected = []
    surroundings = torch.as_tensor(environment[selected], dtype=torch.float64)
    nearby_atoms = [identities[i] for i in selected]
    external = torch.from_numpy(_external_mask(generated, nearby_atoms, flank_left, flank_right))
    internal = torch.from_numpy(_internal_pairs(generated))
    new_radii = _radii([atom[-1] for atom in generated])
    other_radii = _radii([atom[-1] for atom in nearby_atoms])
    external_distance = torch.from_numpy(new_radii[:, None] + other_radii[None, :] - 0.65)
    internal_distance = torch.from_numpy(new_radii[internal[:, 0]] + new_radii[internal[:, 1]] - 0.65)

    terms = _peptide_terms(length)
    bonds = torch.tensor([row[:2] for row in terms[0]])
    lengths = torch.tensor([row[2] for row in terms[0]], dtype=torch.float64)
    angles = torch.tensor([row[:3] for row in terms[1]])
    target_angles = torch.tensor([row[3] for row in terms[1]], dtype=torch.float64)
    cosines = torch.cos(torch.deg2rad(target_angles))
    omega = torch.tensor(terms[2])

    def normalized(vectors):
        return torch.nn.functional.normalize(vectors, dim=-1)

    def errors():
        all_atoms = torch.cat((fixed_left, position, fixed_right), dim=1)
        first, last = all_atoms[:, bonds].unbind(dim=2)
        bond_errors = torch.linalg.vector_norm(first - last, dim=-1) - lengths
        first, center, last = all_atoms[:, angles].unbind(dim=2)
        angle_cos = (normalized(first - center) * normalized(last - center)).sum(dim=-1)
        a, b, c, d = all_atoms[:, omega].unbind(dim=2)
        n1 = normalized(torch.linalg.cross(b - a, c - b, dim=-1))
        n2 = normalized(torch.linalg.cross(c - b, d - c, dim=-1))
        omega_cos = (n1 * n2).sum(dim=-1)
        return bond_errors, angle_cos, omega_cos

    def optimize(steps, positional_weight):
        solver = torch.optim.LBFGS([position], lr=1.0, max_iter=steps, history_size=15,
                                   tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn="strong_wolfe")

        def closure():
            solver.zero_grad()
            bond, cosine, dihedral = errors()
            loss = 170 * bond.square().mean() + 24 * (cosine - cosines).square().mean()
            loss += 7 * (1 + dihedral).mean() + positional_weight * (position - reference).square().mean()
            if len(surroundings):
                separation = torch.cdist(position, surroundings[None, :, :])
                overlaps = torch.relu(external_distance - separation) * external
                loss += 4.5 * overlaps.square().sum() / (len(samples) * length)
            if len(internal):
                distances = torch.linalg.vector_norm(position[:, internal[:, 0]] - position[:, internal[:, 1]], dim=-1)
                loss += 4.5 * torch.relu(internal_distance - distances).square().sum() / (len(samples) * length)
            loss.backward()
            return loss

        solver.step(closure)

    optimize(145, 0.17)
    with torch.no_grad():
        bond, cosine, dihedral = errors()
        displacement = (position - reference).square().sum(dim=-1).mean(dim=-1).sqrt()
        bond_error = bond.abs().amax(dim=-1)
        angle_error = (torch.rad2deg(torch.acos(cosine.clamp(-1, 1))) - target_angles).abs().amax(dim=-1)
        omega_error = (180 - torch.rad2deg(torch.acos(dihedral.clamp(-1, 1)))).amax(dim=-1)
        result = position.detach().numpy().reshape(samples.shape)
    checks = []
    for i in range(len(samples)):
        geometry_passed = bool(bond_error[i] <= _BOND_LIMIT and angle_error[i] <= _ANGLE_LIMIT
                               and omega_error[i] <= _OMEGA_LIMIT and np.isfinite(result[i]).all())
        sterics = steric_check(result[i].reshape(-1, 3), generated, environment, identities, gap)
        score = float(displacement[i] + 4 * bond_error[i] + 0.014 * (angle_error[i] + omega_error[i]))
        checks.append({"sample": i, "score": score, "geometry_passed": geometry_passed,
                       "max_bond_error_angstrom": float(bond_error[i]),
                       "max_angle_error_degrees": float(angle_error[i]),
                       "max_trans_omega_error_degrees": float(omega_error[i]),
                       "flow_displacement_rmsd_angstrom": float(displacement[i]), **sterics,
                       "passed": geometry_passed and sterics["sterics_passed"]})
    return result, checks



def check_backbone(backbone, left, right):
    """Measure the completed backbone, including bonds to both fixed flanks."""
    length = len(backbone)
    xyz = np.concatenate((left, backbone.reshape(-1, 3), right))
    bonds, angles, omegas = _peptide_terms(length)
    pairs = np.array([row[:2] for row in bonds])
    target = np.array([row[2] for row in bonds])
    first, second = xyz[pairs].transpose(1, 0, 2)
    bond = float(np.max(np.abs(np.linalg.norm(first - second, axis=-1) - target)))

    def normalized(vector):
        return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-10)

    indices = np.array([row[:3] for row in angles])
    start, center, end = xyz[indices].transpose(1, 0, 2)
    angle = (normalized(start - center) * normalized(end - center)).sum(axis=-1)
    angle = np.degrees(np.arccos(np.clip(angle, -1, 1)))
    angle = float(np.max(np.abs(angle - [row[3] for row in angles])))
    a, b, c, d = xyz[omegas].transpose(1, 0, 2)
    normal1 = normalized(np.cross(b - a, c - b))
    normal2 = normalized(np.cross(c - b, d - c))
    omega = 180 - np.degrees(np.arccos(np.clip((normal1 * normal2).sum(axis=-1), -1, 1)))
    omega = float(np.max(omega))
    return {"max_bond_error_angstrom": bond, "max_angle_error_degrees": angle,
            "max_trans_omega_error_degrees": omega,
            "geometry_passed": bool(np.isfinite(xyz).all() and bond <= _BOND_LIMIT
                                    and angle <= _ANGLE_LIMIT and omega <= _OMEGA_LIMIT)}


def steric_check(new_xyz, generated, environment, identities, gap):
    """Screen all selected-model heavy atoms, including other chains and ligands."""
    new_xyz = np.asarray(new_xyz, dtype=np.float64)
    environment = np.asarray(environment, dtype=np.float64).reshape(-1, 3)
    if not len(new_xyz) or not np.isfinite(new_xyz).all():
        return {"sterics_passed": False, "severe_heavy_clashes": None, "minimum_nonbonded_angstrom": None}
    left, right = (gap.chain, str(gap.start)), (gap.chain, str(gap.stop + 1))
    pairs = _internal_pairs(generated)
    distances = np.linalg.norm(new_xyz[pairs[:, 0]] - new_xyz[pairs[:, 1]], axis=-1).tolist()
    if len(environment):
        for i, neighbors in enumerate(cKDTree(environment).query_ball_point(new_xyz, 3.5)):
            if not neighbors:
                continue
            current = [identities[j] for j in neighbors]
            keep = _external_mask(generated, current, left, right)[i]
            local = environment[neighbors][keep]
            distances.extend(np.linalg.norm(local - new_xyz[i], axis=-1).tolist())
    closest = min(distances, default=math.inf)
    clashes = sum(value < _CLASH_LIMIT for value in distances)
    return {"sterics_passed": clashes == 0, "severe_heavy_clashes": clashes,
            "minimum_nonbonded_angstrom": closest if math.isfinite(closest) else None}
