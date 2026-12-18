"""A locally unobstructed probe-center comparison and a nearest-wall control."""

import numpy as np
from scipy.spatial import cKDTree


def directions(x, count=42):
    # Tie orientation to a non-collinear frame in the protein. No global lattice.
    a = x - x[0]
    e = a[np.argmax(np.linalg.norm(a, axis=1))]
    e = e / np.linalg.norm(e)
    perpendicular = np.cross(a, e)
    f = perpendicular[np.argmax(np.linalg.norm(perpendicular, axis=1))]
    f = f / np.linalg.norm(f)
    frame = np.array([e, f, np.cross(e, f)])
    i = np.arange(count)
    z = 1 - (2 * i + 1) / count
    r = np.sqrt(1 - z * z)
    theta = i * np.pi * (3 - np.sqrt(5))
    return np.column_stack([r * np.cos(theta), r * np.sin(theta), z]) @ frame


def probe(x, n, elements):
    """Probe-expanded atom spheres. Local test only, including buried voids."""
    x = x.astype("f8")
    vdw = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "SE": 1.90, "P": 1.80}
    if len(x) != len(elements) or not set(elements).issubset(vdw):
        raise ValueError("Probe control needs explicit C, N, O, S, Se or P elements.")
    r = np.array([vdw[atom] + 1.4 for atom in elements])
    tree = cKDTree(x)
    # First remove points buried below the smallest possible exclusion radius.
    # Then test exclusion for each atomic radius individually.
    for resolution in (42, 162):
        unit = directions(x, resolution)
        q = (x[:, None] + r[:, None, None] * unit).reshape(-1, 3)
        q = q[tree.query(q, k=1)[0] >= r.min() - 1e-7]
        for radius in np.unique(r):
            q = q[cKDTree(x[r == radius]).query(q)[0] >= radius - 1e-7]
        if len(q) >= n:
            break
    if len(q) < n:
        raise ValueError("insufficient local surface points")
    d, i = tree.query(q, k=36)
    priority = -np.linalg.norm(
        ((x[i] - q[:, None]) / d[:, :, None]).mean(1), axis=1
    ) - 0.10 * d.mean(1)
    ix = np.argsort(-priority, kind="stable")
    taken = []
    neighbor = cKDTree(q)
    skip = np.zeros(len(q), bool)
    for j in ix:
        if skip[j]:
            continue
        taken.append(j)
        skip[neighbor.query_ball_point(q[j], 3.0)] = True
        if len(taken) == n:
            break
    take = np.array(taken)
    if len(take) < n:
        take = np.r_[take, ix[~np.isin(ix, take)]]
    selected = q[take[:n]].astype("f")
    for radius in np.unique(r):
        if np.min(cKDTree(x[r == radius]).query(selected)[0]) < radius - 1e-4:
            raise ValueError("Probe violates the local exclusion radius")
    return selected


def wall_anchor(x, orig):
    """Snap priority points in order to the nearest as-yet unused atom."""
    tree = cKDTree(x)
    near = tree.query(orig, k=16)[1]
    taken = []
    seen = set()
    for i, ids in enumerate(near):
        key = next((j for j in ids if j not in seen), None)
        if key is None:
            key = next(j for j in tree.query(orig[i], k=len(orig))[1] if j not in seen)
        taken.append(key)
        seen.add(key)
    if len(seen) != len(orig):
        raise ValueError("Wall anchor assignment failed")
    return x[taken].astype("f")
