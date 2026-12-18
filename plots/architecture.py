"""Analytical plots from saved validation data. Use the original science environment with numpy/scipy/matplotlib."""

from pathlib import Path
import csv, zipfile, sys, collections, numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import matplotlib as mpl

D = Path(".")
P = D / "data"


def read(f):
    with open(f) as h:
        return list(csv.DictReader(h))


teal = "#007D74"
gold = "#BB500E"
navy = "#20384E"
blue = "#386EA2"
grey = "#6C7987"
grid = "#DAE2E7"
pale = "#EFF6F8"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.edgecolor": grid,
        "axes.labelcolor": navy,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "text.color": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "ytick.major.size": 0,
        "xtick.major.size": 2,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def save(fig, n):
    for ext in ["png", "svg"]:
        fig.savefig(f"figures/{n}." + ext, dpi=365, facecolor="white")
    plt.close(fig)


def title(ax, s, x=-0.01):
    ax.text(
        x,
        1.055,
        s,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        weight="bold",
        fontsize=9.2,
    )


def base(ax, axis="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=grid, lw=0.55)
    ax.tick_params(labelsize=7.4)


import voidseek as void_cpu

raw = (D / "examples/Q7WY78.pdb").read_text()
X = np.array(
    [
        [float(l[i : i + 8]) for i in (30, 38, 46)]
        for l in raw.splitlines()
        if l.startswith("ATOM  ") and l[12:16].strip() == "CA"
    ]
)
q = void_cpu.points(
    np.array(
        [
            [float(l[i : i + 8]) for i in (30, 38, 46)]
            for l in raw.splitlines()
            if l.startswith("ATOM  ") and l[76:78].strip() not in ["H", "D"]
        ]
    ),
    max(24, round(len(X) * 0.425)),
    np.eye(3),
    True,
)
from scipy.spatial import cKDTree

# local frame defined by the C-alpha atoms in the archived example
q0 = q[55]


def unit(v):
    return v / np.linalg.norm(v)


u = unit(X[271] - X[159])
w = unit(np.cross(u, X[159] - q0))
v = np.cross(w, u)
U = np.stack([u, v, w], 1)
vec = (X - q0) @ U
L = [
    l
    for l in raw.splitlines()
    if l.startswith("ATOM  ") and l[76:78].strip() not in ["H", "D"]
]
x = np.array([[float(l[i : i + 8]) for i in (30, 38, 46)] for l in L])
d, j = cKDTree(x).query(q0, k=24)
at = (x - q0) @ U
tp = (q - q0) @ U
assert 159 in cKDTree(X).query(q0, k=16)[1] and 55 in cKDTree(q).query(X[271], k=10)[1]
print("Nearest atom", d[0], "A. Residue positions", vec[[159, 271]].round(3))
fig = plt.figure(figsize=(7.05, 5.83))


def lab(x, y, s):
    fig.text(x, y, s, fontsize=10.8, weight="bold", ha="left", color=navy)


lab(0.012, 0.953, "A   Cavity tokens")
lab(0.512, 0.953, "B   A token and its walls")
a = fig.add_axes([0.013, 0.552, 0.46, 0.376])
a.set_aspect("equal")
a.axis("off")
a.plot(*vec[:, :2].T, color="#99A9B3", lw=1.15, alpha=0.85, zorder=1)
a.scatter(*vec[:, :2].T, s=7, c="#AEBAC5", lw=0, zorder=2)
a.scatter(*tp[:, :2].T, marker="D", s=17, c=teal, ec="white", lw=0.5, zorder=3)
a.add_patch(Circle((0, 0), 8.4, fill=False, color=gold, lw=1.45, zorder=5))
a.scatter(0, 0, marker="D", s=32, ec="white", fc=gold, lw=0.7, zorder=6)
a.autoscale_view()
b = fig.add_axes([0.51, 0.552, 0.48, 0.376])
b.set_aspect("equal")
b.axis("off")
b.set(xlim=(-10.5, 10.5), ylim=(-8.45, 8.45))
# Thin section. Distances from the token were measured in 3D, before projection.
show = np.where((abs(at[:, 2]) < 1.4) & (np.linalg.norm(at[:, :2], axis=1) < 8.35))[0]
for i, k in cKDTree(x[show]).query_pairs(1.9):
    b.plot(*at[show[[i, k]], :2].T, lw=1.9, c="#A0AFBA", zorder=1)
cols = {"C": "#8697A7", "N": "#3F6AAD", "O": "#C74734", "S": "#D2940C"}
for i in show:
    b.scatter(
        *at[i, :2],
        s=37,
        fc=cols.get(L[i][76:78].strip(), "#A4ABB5"),
        ec="white",
        lw=0.52,
        zorder=2,
    )
for index, name in [(159, "Val160"), (271, "Ile272")]:
    pt = vec[index, :2]
    start, end = (pt, (0, 0)) if index == 159 else ((0, 0), pt)
    b.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            color=navy,
            shrinkA=5,
            shrinkB=5,
            mutation_scale=11,
            lw=1.5,
            zorder=6,
        )
    )
    b.scatter(*pt, s=62, fc=blue, ec="white", lw=0.8, zorder=5)
    b.text(
        pt[0],
        pt[1] + 0.9,
        name,
        ha="center",
        va="bottom",
        size=8.3,
        weight="bold",
        bbox=dict(fc="white", ec="none", alpha=0.92, pad=0.7),
        zorder=8,
    )
b.scatter(0, 0, s=58, marker="D", c=gold, ec="white", lw=0.8, zorder=7)
b.text(0, -1.46, "Token position", color=gold, ha="center", weight="bold", size=8.3)
fig.text(0.245, 0.528, "322 residues  ·  137 tokens", size=8.8, ha="center")
fig.text(0.748, 0.528, "Nearest heavy atom  %.2f Å" % d[0], size=8.8, ha="center")
fig.add_artist(
    plt.Line2D(
        [0.014, 0.985],
        [0.497, 0.497],
        transform=fig.transFigure,
        color="#A9B7BF",
        lw=0.7,
    )
)
lab(0.012, 0.45, "C   Bidirectional attention")
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis("off")


def box(x, y, t, s, c, fill, w=0.364):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - 0.032),
            w,
            0.064,
            boxstyle="round,pad=0.004,rounding_size=.007",
            ec=c,
            lw=0.8,
            fc=fill,
        )
    )
    ax.text(
        x, y + 0.009, t, ha="center", va="center", fontsize=9.15, weight="bold", color=c
    )
    ax.text(x, y - 0.015, s, ha="center", va="center", fontsize=8.15)


def arr(x, y, xx, yy, c=grey):
    ax.add_patch(
        FancyArrowPatch(
            (x, y),
            (xx, yy),
            arrowstyle="-|>",
            color=c,
            mutation_scale=10,
            lw=1.25,
            shrinkA=0,
            shrinkB=0,
        )
    )


def arrowlabel(y, t, c):
    ax.text(
        0.5,
        y + 0.011,
        t,
        ha="center",
        va="bottom",
        color=c,
        fontsize=8.1,
        weight="bold",
    )


l = 0.206
r = 0.794
for k, t, s in [
    (l, "Residue features", "15 descriptors per residue"),
    (r, "Cavity wall features", "24 heavy atoms per token"),
]:
    box(k, 0.386, t, s, navy, "#F3F6F8")
    arr(k, 0.349, k, 0.315)
box(l, 0.277, "Residue attention", "10 residues per residue", blue, "#EFF5FB")
box(r, 0.277, "Token update", "16 residues per token", teal, "#E8F6F1")
arr(0.393, 0.277, 0.607, 0.277, blue)
arrowlabel(0.277, "Residue states", blue)
arr(l, 0.24, l, 0.202, blue)
box(l, 0.164, "Residue update", "10 tokens per residue", blue, "#EFF5FB")
arr(r, 0.24, r, 0.088, teal)
arr(r, 0.164, 0.393, 0.164, teal)
arrowlabel(0.164, "Token states", teal)
arr(l, 0.127, l, 0.088, blue)
box(l, 0.05, "Contact prediction", "One score per residue", gold, "#FFF6ED")
box(r, 0.05, "Site localization", "Equivariant displacement", gold, "#FFF6ED")
arr(0.393, 0.05, 0.607, 0.05, gold)
arrowlabel(0.05, "Contact weights", gold)
save(fig, "Fig1")
