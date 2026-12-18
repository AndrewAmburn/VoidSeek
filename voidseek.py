"""VoidSeek. Rank contacts and predict centers for one prepared protein chain.

No reference ligand or site is read. Coordinates and the outputs use angstroms.
See the accompanying README for preprocessing assumptions and model limits.
"""

from pathlib import Path
from types import SimpleNamespace
import argparse, time
import numpy as np
from scipy.spatial import cKDTree, Delaunay
from scipy.special import expit
from scipy.special import softmax


# Key names also identify the checkpoint files. Explicit lookup prevents
# assigning the contact head a wall encoding from a different placement.
PLACEMENTS = {
    "updated": "cavity",
    "static": "cavity",
    "outward": "outward",
    **{f"{p}-{r}": p for p in ("probe", "anchor", "alpha") for r in ("static", "updated")},
}


def uses_static_return(mode):
    return mode == "static" or mode.endswith("-static")


def token_positions(mode, ca, atoms, records):
    if mode not in PLACEMENTS:
        raise ValueError("unknown model")
    count = max(24, round(0.425 * len(ca)))
    placement = PLACEMENTS[mode]
    if placement == "outward":
        return outward_probe(ca, count)
    if placement == "alpha":
        return ca[np.linspace(0, len(ca) - 1, count).round().astype(int)]
    if placement == "probe":
        from placements import probe

        return probe(atoms, count, [row[76:78].strip().upper() for row in records])
    q = points(atoms, count, np.eye(3), True)
    if placement == "anchor":
        from placements import wall_anchor

        return wall_anchor(atoms, q)
    return q


def outward_probe(ca, n):
    """Generate the comparison points. These need not lie on a solvent surface."""
    base = ca[np.linspace(0, len(ca) - 1, n).round().astype(int)]
    ds, ids = cKDTree(ca).query(base, k=24)
    w = np.exp(-((ds / 7.0) ** 2))
    vec = (w[..., None] * (base[:, None] - ca[ids])).sum(1)
    return (base + 4.5 * vec / np.linalg.norm(vec, axis=1, keepdims=True).clip(0.001)).astype(
        "f"
    )


def points(x, n, Mrot, stable):
    """Rank Delaunay circumcenters by enclosure and proximity to heavy atoms."""
    x = x.astype("f8") @ Mrot
    cells = Delaunay(x).simplices
    v = x[cells].astype("f8")
    M = v[:, 1:] - v[:, :1]
    ok = np.abs(np.linalg.det(M)) > 1.0e-6
    M = M[ok]
    R = np.linalg.solve(2 * M, (M * M).sum(2)[:, :, None]).squeeze(2)
    rr = np.linalg.norm(R, axis=1)
    p = v[ok, 0] + R
    keep = (rr > 3.4) & (rr < 6.2)
    if keep.sum() < n:
        keep = (rr > 2.65) & (rr < 6.35)
    q = p[keep]
    if len(q) < 10:
        raise ValueError("Too few candidate points. Check atom coverage and coordinate units.")
    d, i = cKDTree(x).query(q, k=36)
    priority = -np.linalg.norm(
        ((x[i] - q[:, None]) / d[:, :, None]).mean(1), axis=1
    ) - 0.10 * d.mean(1)
    ix = np.argsort(-priority)
    if not stable:
        cell = np.floor((q - q.min(0)) / 3.8).astype("i4")
        ii = np.unique(cell[ix], axis=0, return_index=True)[1]
        take = ix[np.sort(ii)]
    else:
        # Replace axis-aligned cell binning by radius thinning in three dimensions.
        taken = []
        tree = cKDTree(q)
        skip = np.zeros(len(q), bool)
        for j in ix:
            if skip[j]:
                continue
            taken.append(j)
            skip[tree.query_ball_point(q[j], 3.0)] = True
            if len(taken) == n:
                break
        take = np.array(taken)
    if len(take) < n:
        take = np.r_[take, ix[~np.isin(ix, take)]]
    return (q[take[:n]] @ Mrot.T).astype("f")


def select(q, h):
    score = expit(h[:, :3]) @ np.array([0.55, 0.15, 0.30])
    P = []
    for i in np.argsort(-score, kind="stable"):
        b = np.linalg.norm(q - q[i], axis=1) < 5
        c = np.average(q[b] + h[b, 3:], 0, weights=np.maximum(score[b], 1.0e-6) ** 2)
        if not P or np.linalg.norm(P - c, axis=1).min() >= 7:
            P.append(c)
        if len(P) == 3:
            break
    return np.array(P)


def wall(q, x, t, ds, *, with_indices=False):
    """Build 36 local features per point from 24 neighboring heavy atoms."""
    d, i = cKDTree(x).query(q, k=24)
    normal = (q[:, None] - x[i]) / d.clip(0.01)[:, :, None]
    dot = (normal * ds[i]).sum(2)
    feat = [d[:, 0], d[:, 3], d[:, 7], d[:, 15], d[:, -1]]
    for u in [3.5, 5.5]:
        w = np.exp(-np.square(d / u))
        feat.extend([w.sum(1), np.linalg.norm((w[:, :, None] * normal).sum(1), axis=1)])
        feat.extend(np.linalg.eigvalsh(np.einsum("ijk,ijl,ij->ikl", normal, normal, w)).T)
    for typ in [0, 1, 2, 3, 14, 15, 16]:
        mask = t[i] == typ
        feat.extend(
            [
                np.where(mask, d, 10).min(1).clip(0, 8),
                ((d < 4.3) & mask).sum(1),
                (mask * np.exp(-(((d - 2.9) / 0.6) ** 2)) * dot.clip(0)).sum(1),
            ]
        )
    features = np.stack(feat, 1).astype("f")
    return (features, i) if with_indices else features


def featurize(raw, mode="updated", experimental=False, *, inspect_wall=False):
    """Read coordinates, derive geometric features, and build directed edges."""
    records = raw.splitlines()
    if sum(l.startswith("MODEL ") for l in records) > 1:
        raise ValueError("one model per file required")
    if not any(l.startswith("ATOM  ") for l in records):
        raise ValueError("Expected PDB ATOM records. Convert mmCIF to PDB first.")
    if any(len(l) < 66 for l in records if l.startswith("ATOM  ")):
        raise ValueError(
            "Truncated PDB row. Keep the fixed-width PDB columns through the B factor."
        )
    lines = [
        l
        for l in records
        if l.startswith("ATOM  ")
        and l[16] in " A1"
        and l[76:78].strip() not in ["D", "H"]
        and float(l[54:60]) >= 0.5
    ]
    if len({l[21] for l in lines}) != 1 or any(l[26] != " " for l in lines):
        raise ValueError("single chain without insertion codes required")
    x = np.array([[float(l[i : i + 8]) for i in [30, 38, 46]] for l in lines], "f")
    t = np.array(
        [
            dict(C=0, N=1, O=2, S=3).get(l[76:78].strip(), 6)
            + (14 if l[12:16].strip() in ["N", "C", "O", "CA"] else 0)
            for l in lines
        ]
    )
    ids = np.array([i for i, l in enumerate(lines) if l[12:16].strip() == "CA"])
    ca = x[ids]
    n = len(ca)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite atom coordinates")
    aa = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
    symbols = dict(zip(aa, "ARNDCQEGHILKMFPSTWYV"))
    seq = "".join(symbols.get(lines[i][17:20], "X") for i in ids)
    pl = np.array([float(lines[i][60:66]) for i in ids])
    if experimental:
        pl.fill(90)
    if not 40 <= n <= 2500 or not np.all((pl >= 0) & (pl <= 100)):
        raise ValueError("expected 40–2500 residues and pLDDT in B factors")
    atomids = np.array([int(l[22:26]) for l in lines])
    if (
        not np.array_equal(atomids[ids], np.arange(n) + 1)
        or atomids.min() != 1
        or atomids.max() != n
    ):
        raise ValueError("expected contiguous residue numbers 1..N")
    if len(lines) > 32 * n or len({(i, l[12:16]) for i, l in zip(atomids, lines)}) != len(
        lines
    ):
        raise ValueError(
            "Duplicate atoms or excessive atom count. Select a single alternate conformer."
        )
    if len(lines) < 3 * n or len(lines) < 48:
        raise ValueError(
            "Please use a heavy-atom structure. A backbone trace alone is insufficient."
        )
    if np.linalg.matrix_rank(ca - ca.mean(0)) < 3:
        raise ValueError("Protein coordinates must span three dimensions.")
    atomids -= 1
    pl = pl / 100.0
    tree = cKDTree(ca)
    dist, near = tree.query(ca, k=24)
    dx = ca[near] - ca[:, None]
    hyd = np.array([float(v in "VILMFWY") for v in seq])
    weights = np.exp(-((dist / 7.0) ** 2))
    weights /= weights.sum(1, keepdims=True)
    context = (dx * weights[:, :, None]).sum(1)
    xt = cKDTree(x)
    atomdist = xt.query(ca, k=48)[0]
    cf = np.c_[
        pl,
        hyd,
        dist[:, [4, 8, 12, 16, 23]],
        atomdist[:, [3, 7, 15, 31, 47]],
        np.linalg.norm(context, axis=1),
        pl[near].mean(1),
        hyd[near].mean(1),
    ]
    q = token_positions(mode, ca, x, lines)
    b = xt.query_pairs(1.9, output_type="ndarray")
    dirs = np.zeros_like(x)
    for i, j in [b.T, b[:, ::-1].T]:
        np.add.at(dirs, i, x[i] - x[j])
    dirs /= np.linalg.norm(dirs, axis=1).clip(0.1)[:, None]

    v = q
    top = cKDTree(v).query(ca, k=10)[1]
    side = np.full((n, 10), 30.0)
    np.minimum.at(side, atomids, np.linalg.norm(v[top[atomids]] - x[:, None], axis=2))
    idx = tree.query(v, k=16)[1]
    z, wall_ids = wall(q, x, t, dirs, with_indices=True)

    d = SimpleNamespace(x=ca, q=q, j=top, I=idx, side=side.astype("f"), nb=near[:, 1:11])
    d.placement = PLACEMENTS[mode]
    if inspect_wall:
        d.wall_indices = wall_ids
        d.atom_xyz = x
        d.atom_residue = atomids
        d.atom_names = [line[12:16].strip() for line in lines]
        d.elements = [line[76:78].strip() or "?" for line in lines]
    d.dx = d.x[d.nb] - d.x[:, None]
    d.rq = d.q[d.j] - d.x[:, None]
    d.qr = d.x[d.I] - d.q[:, None]
    d.cf = cf.astype("f")
    d.z = z.astype("f")
    return d, seq


def forward(state, d, static=False):
    """One fit. Attention passes from residues to tokens and back to residues."""

    def linear(k, x):
        return x @ state[k + ".weight"].T + state[k + ".bias"]

    def mlp(k, x):
        a = linear(k + ".0", x)
        a = a - a.mean(-1, keepdims=True)
        a = a / np.sqrt((a * a).mean(-1, keepdims=True) + 1.0e-5)
        a = a * state[k + ".1.weight"] + state[k + ".1.bias"]
        return linear(k + ".4", a * expit(a))

    def message(k, src, nb, dx, side=None, weight=None):
        dist = np.linalg.norm(dx, axis=-1, keepdims=True)
        s = dist if side is None else side[:, :, None]
        w = np.zeros_like(dist) if weight is None else weight[:, :, None]
        radial = np.exp(-0.5 * (dist - state[k + ".r"]) ** 2)
        inp = np.concatenate(
            [
                np.broadcast_to(src[:, None], nb.shape),
                nb,
                radial,
                np.minimum(s, 16) / 8,
                np.exp(-0.25 * (s - 4) ** 2),
                w,
            ],
            axis=-1,
        )
        a = mlp(k + ".phi", inp)
        p = (
            softmax(a[:, :, :4], axis=1)[..., None] * a[:, :, 4:].reshape(*a.shape[:2], 4, 8)
        ).reshape(*a.shape[:2], 32)
        v = (dx / dist.clip(0.01)).swapaxes(1, 2) @ p
        return np.column_stack([p.sum(1), np.linalg.norm(v, axis=1)]), v[:, :, :8]

    r = mlp("start", d.C)
    local, D = message("rr", r, r[d.nb], d.dx)
    r = r + mlp("rrout", np.column_stack([r, local]))
    q = mlp("qinit", d.Z)
    inward, B = message("inward", q, r[d.I], d.qr)
    initial = q
    q = q + mlp("qout", np.column_stack([q, inward]))
    # The static model only changes the state returned to residues.
    feed = initial if static else q
    out, H = message(
        "outward", r, feed[d.j], d.rq, d.side, expit(linear("peak", feed).ravel()[d.j])
    )
    r = r + mlp("rout", np.column_stack([r, out, (D * H).sum(1)]))
    y = mlp("contact", r).ravel()
    ww = softmax(y[d.I], axis=1)
    p = d.qr / np.linalg.norm(d.qr, axis=2, keepdims=True).clip(0.01)
    C = p.swapaxes(1, 2) @ (ww[:, :, None] * r[d.I, :8])
    pred = mlp("vote", np.column_stack([q, inward, (B * C).sum(1)]))
    step = (np.concatenate([B, C], axis=-1) @ pred[:, 3:, None]).squeeze(2)
    step *= 6 / np.linalg.norm(step, axis=1, keepdims=True).clip(6.0)
    return y, np.column_stack([pred[:, :3], step])


class Predictor:
    """Apply four frozen fits with their matching normalization statistics."""

    def __init__(self, mode="updated", weights_dir=None):
        if mode not in PLACEMENTS:
            raise ValueError("unknown model")
        self.mode = mode
        directory = (
            Path(__file__).parent / "weights" if weights_dir is None else Path(weights_dir)
        )
        path = directory / (mode + ".npz")
        with np.load(path, allow_pickle=False) as state:
            self.stats = {k: state[k] for k in ("Zmu", "Zsd", "Cmu", "Csd")}
            self.nets = [
                {k[2:]: state[k] for k in state.files if k.startswith(str(i) + "_")}
                for i in range(4)
            ]

    def predict(self, raw, experimental=False):
        """Return sequence, raw contact logits, ranked centers, and initial positions."""
        d, seq = featurize(raw, self.mode, experimental)
        score, centers = self.predict_graph(d)
        return seq, score, centers, d.q

    def predict_graph(self, graph):
        """Score a prepared graph without mutating it. Static and updated share geometry."""
        placement = PLACEMENTS[self.mode]
        if graph.placement != placement:
            raise ValueError("Graph and model use different token placements.")
        # Only normalized C and Z are local to this fit. The graph arrays are read-only here.
        d = SimpleNamespace(**vars(graph))
        for key, arr in [("Z", d.z), ("C", d.cf)]:
            setattr(
                d,
                key,
                ((arr - self.stats[key + "mu"]) / self.stats[key + "sd"].clip(0.005)).clip(
                    -5, 5
                ),
            )
        Y, H = zip(*[forward(model, d, uses_static_return(self.mode)) for model in self.nets])
        score = np.mean(Y, 0)
        h = np.mean(H, 0)
        if not np.isfinite(h).all() or not np.isfinite(score).all():
            raise ValueError("nonfinite output")
        return score, select(d.q, h)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdb", type=Path, help="one contiguous chain, residue numbers 1..N")
    p.add_argument("--out", type=Path, required=True, help="new directory for CSV files")
    p.add_argument("--model", choices=tuple(PLACEMENTS), default="updated")
    p.add_argument(
        "--experimental",
        action="store_true",
        help="replace experimental B factors with constant confidence 90",
    )
    p.add_argument(
        "--weights-dir", type=Path, help="directory of locally fitted model archives"
    )
    args = p.parse_args()
    model = Predictor(args.model, args.weights_dir)
    start = time.perf_counter()
    try:
        seq, s, c, q = model.predict(args.pdb.read_text(), experimental=args.experimental)
    except (ValueError, OSError, RuntimeError) as exc:
        p.error(str(exc).splitlines()[0])
    args.out.mkdir(exist_ok=False, parents=True)
    with open(args.out / "residues.csv", "w") as fp:
        print("rank,residue,aa,contact_logit", file=fp)
        for rank, i in enumerate(np.argsort(-s, kind="stable"), 1):
            print(rank, i + 1, seq[i], s[i], sep=",", file=fp)
    for name, a in [("centers", c), ("positions", q)]:
        np.savetxt(
            args.out / (name + ".csv"),
            a,
            delimiter=",",
            fmt="%.5f",
            header="x,y,z",
            comments="",
        )
    print(
        args.model,
        len(seq),
        "residues",
        len(q),
        "positions",
        len(c),
        "centers in",
        round(time.perf_counter() - start, 3),
        "seconds after setup",
    )
