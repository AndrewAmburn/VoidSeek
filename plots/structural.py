"""View orthogonal projection of reference ligand, protein overlap and proximity to cavity tokens."""

from pathlib import Path
import numpy as np, csv
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

plt.rcParams.update(
    {"font.family": "DejaVu Sans", "svg.fonttype": "none", "font.size": 10}
)
ink = "#18354a"
green = "#00776b"
amber = "#be4c19"
grey = "#abc1cd"
blue = "#2e6396"
base = Path("data")
data = np.load(base / "case_distances.npz")
meta = {r["family"]: r for r in csv.DictReader((base / "clark32.csv").open())}
fig = plt.figure(figsize=(8.5, 7.25))


def orient(x):
    # Choose the ligand-only viewing direction that best separates nearby nonbonded atoms. Both proteins share it.
    y = x - x.mean(0)
    _, _, v = np.linalg.svd(y, full_matrices=False)
    if np.linalg.det(v) < 0:
        v[-1] *= -1
    options = Rotation.random(800, random_state=17).as_matrix()
    i, j = np.triu_indices(len(x), k=1)
    d = cdist(y, y)[i, j]
    p = (y @ options)[:, :, :2]
    observed = np.linalg.norm(p[:, i] - p[:, j], axis=2)
    score = (
        np.clip(1 - observed / d.clip(0.1), 0, None) ** 3 * (d < 2.0)
        + (np.clip(1.4 - observed, 0, None) ** 2) * (d >= 2.0)
    ).sum(1)
    z = options[np.argmin(score)]
    a, s, b = np.linalg.svd(y @ z[:, :2], full_matrices=False)
    return z[:, :2] @ b.T


for j, (key, name) in enumerate([("92", "IFM"), ("94", "NAD"), ("287", "ADP")]):
    r = meta[key]
    pre = key + "_"
    l = data[pre + "lig"]
    n = len(l)
    M = orient(l)
    rel = lambda t: (t - l.mean(0)) @ M
    x = rel(l)
    edges = np.transpose(np.where(np.triu(cdist(l, l) < 1.96, k=1)))
    assert len(edges) >= n - 1
    cy = 0.732 - 0.256 * j
    fig.text(0.037, cy + 0.032, name, weight="bold", color=ink, fontsize=14)
    fig.text(0.037, cy - 0.005, "Reference", color="#536676", size=9.5)
    fig.text(0.037, cy - 0.036, r["H0"].upper() + " " + r["H0c"], color=ink, size=10.5)
    for k, (st, left) in enumerate([("A1", 0.173), ("H1", 0.489)]):
        ax = fig.add_axes([left, cy - 0.074, 0.29, 0.174])
        ax.axis("off")
        ax.set_aspect("equal")
        bounds = np.ptp(x, axis=0)
        span = max(8, bounds[0] + 2.2, (bounds[1] + 2.2) * 1.77)
        cx, h = (x.max(0) + x.min(0)) * 0.5
        ax.set_xlim(cx - span / 2, cx + span / 2)
        ax.set_ylim(h - span / 3.82, h + span / 3.82)
        q = data[pre + st + "tokens"]
        prot = data[pre + st + "atoms"]
        hit = q < 2.5
        clash = prot < 2
        assert (
            abs(clash.mean() - float(r["clash" + st])) < 1.0e-8
            and abs(hit.mean() - float(r["coverage" + st])) < 1.0e-8
        )
        for i, h in edges:
            ax.plot(*x[[i, h]].T, color=ink, lw=1.4, zorder=2)
        for i, (a, b) in enumerate(x):
            if hit[i]:
                ax.scatter(
                    a,
                    b,
                    facecolor="none",
                    edgecolor=green,
                    lw=1.35,
                    s=109 if n <= 12 else 58,
                    zorder=4,
                )
            ax.scatter(
                a,
                b,
                color=amber if clash[i] else "#bfd1db",
                edgecolor="white",
                lw=0.5,
                s=52 if n <= 12 else 30,
                zorder=5,
            )
        fig.text(
            left + 0.145,
            cy - 0.095,
            f"{r[st].upper()} {r[st+'c']}    {clash.sum()}/{n} overlap",
            ha="center",
            color=ink,
            size=9.6,
        )
    ax = fig.add_axes([0.814, cy - 0.064, 0.154, 0.16])
    ax.set_ylim(-0.45, 1.45)
    ax.set_xlim(0, 1.03)
    ax.axis("off")
    for h, st in enumerate(["H1", "A1"]):
        val = float(r["void" + st])
        ax.plot([0, 1], [h, h], color="#e4ecf0", lw=6, solid_capstyle="butt")
        ax.plot([0, val], [h, h], color=[green, blue][h], lw=6, solid_capstyle="butt")
        ax.text(
            0,
            h + 0.21,
            ("Holo  " if not h else "Apo    ") + format(val, ".3f"),
            color=ink,
            va="bottom",
            size=9.6,
        )
    if j != 2:
        fig.add_artist(
            Line2D([0.04, 0.97], [cy - 0.129, cy - 0.129], color="#d6e0e6", lw=0.8)
        )
for left, label in [
    (0.038, "Ligand"),
    (0.318, "Apo"),
    (0.634, "Holo"),
    (0.814, "Contact AP"),
]:
    fig.text(
        left,
        0.91,
        label,
        ha="center" if left in (0.318, 0.634) else "left",
        color=ink,
        weight="bold",
        size=12,
    )
for left, label, c in [
    (0.07, "Ligand atom", grey),
    (0.347, "Protein within 2 Å", amber),
    (0.647, "Token within 2.5 Å", green),
]:
    fig.add_artist(
        Line2D(
            [left],
            [0.049],
            marker="o",
            ms=8,
            mew=1.3,
            mfc="white" if c == green else c,
            mec=c,
            transform=fig.transFigure,
        )
    )
    fig.text(left + 0.023, 0.049, label, va="center", color=ink, fontsize=10)
for ext in ["png", "svg"]:
    fig.savefig("figures/FigS1." + ext, dpi=320, facecolor="white")
