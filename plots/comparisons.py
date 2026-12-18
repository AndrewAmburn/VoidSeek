from pathlib import Path
import csv, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
    }
)
base = Path("examples")
ink = "#18354a"
blue = "#2e6396"
green = "#00776b"
amber = "#ba5017"


def save(fig, k):
    for ext in ["png", "svg"]:
        fig.savefig("figures/Fig" + k + "." + ext, dpi=425, facecolor="white")
    plt.close(fig)


X = Path("data")
Y = {
    (r["panel"], r["arch"], r["metric"]): r
    for r in csv.DictReader(open(X / "factorial_summary.csv"))
}
from matplotlib.lines import Line2D

plt.rcParams.update(
    {
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "text.color": ink,
        "axes.edgecolor": "#82909A",
        "ytick.major.size": 0,
        "xtick.major.size": 3,
        "axes.labelsize": 9.5,
    }
)
grey = "#708599"


def report(x):
    return ("%+.3f" % x).replace("-", "−") if abs(x) >= 0.0005 else "0.000"


def dot(a, d, y, c, m="o"):
    v, l, h = map(float, [d["value"], d["lo"], d["hi"]])
    a.plot([l, h], [y, y], c=c, lw=1.6, solid_capstyle="round", zorder=5)
    a.scatter(v, y, s=39, c=c, marker=m, ec="white", lw=0.66, zorder=6)
    a.text(
        1.005,
        y,
        report(v),
        size=8.45,
        va="center",
        transform=a.get_yaxis_transform(),
        color=c,
        weight="bold",
    )


def axes(a, xlim, ylim, ticks):
    a.set(xlim=xlim, ylim=ylim, xticks=ticks)
    a.tick_params(labelsize=8.6)
    a.axvline(0, c="#596E81", lw=1, zorder=2)
    a.set_axisbelow(True)
    a.grid(axis="x", color="#DCE3E8", lw=0.6)


def key(fig, x, y, c, m, t):
    fig.add_artist(
        Line2D([x], [y], lw=0, c=c, marker=m, ms=6, transform=fig.transFigure)
    )
    fig.text(x + 0.02, y, t, size=9, va="center")


fig = plt.figure(figsize=(7.15, 3.65))
key(fig, 0.178, 0.938, green, "o", "Structure only")
key(fig, 0.474, 0.938, blue, "s", "With ESM-2 and P2Rank")
for j, (k, t) in enumerate(
    [
        ("feedback_cavity", "A   Updating cavity tokens"),
        ("placement_updated", "B   Changing token positions"),
    ]
):
    left = 0.16 + 0.425 * j
    ax = fig.add_axes([left, 0.162, 0.304, 0.604])
    axes(ax, (-0.03, 0.135), (-0.53, 2.53), [0, 0.05, 0.10])
    fig.text(left - 0.013, 0.82, t, weight="bold", size=9.35)
    ax.set_xlabel("Difference in contact AP", labelpad=5)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(["Original", "BioLiP", "PocketWatch"] if not j else [])
    for y, p in enumerate(["full", "BioLiP", "PocketWatch"]):
        for h, c, m, delta in [
            ("compact", green, "o", 0.137),
            ("context", blue, "s", -0.137),
        ]:
            dot(ax, Y[p, h, k], 2 - y + delta, c, m)
    for y in [0.5, 1.5]:
        ax.axhline(y, lw=0.65, color="#DDE5EA")
save(fig, "2")
K = {r["key"]: r for r in csv.DictReader(open(X / "state_comparisons.csv"))}
L = {r["metric"]: r for r in csv.DictReader(open(X / "atom_summary.csv"))}
cl = list(csv.DictReader(open(X / "clark32.csv")))
at = {r["family"]: r for r in csv.DictReader(open(X / "atom_detail.csv"))}


def delta(y, z):
    return np.array([float(r["void" + y]) - float(r["void" + z]) for r in cl])


def clash(k):
    return np.array([float(at[r["family"]]["fraction2.0" + k]) for r in cl])


D = delta("H1", "A1")
A = delta("A2", "A1")
ov = clash("A1") - clash("H1")
fig = plt.figure(figsize=(7.15, 4.12))
rng = np.random.default_rng(1221)
left = 0.32
width = 0.571
for j, items in enumerate(
    [
        [
            ("Holo − apo  (263)", D, K["void_H1A1"], green),
            ("Apo − apo  (263)", A, K["void_A2A1"], grey),
        ],
        [
            ("Greater in apo  (71)", D[ov > 0], L["more_clash"], green),
            ("Equal  (168)", D[ov == 0], L["equal_clash"], grey),
            ("Greater in holo  (24)", D[ov < 0], L["less_clash"], amber),
        ],
    ]
):
    bot = [0.626, 0.144][j]
    h = 0.113 * len(items)
    ax = fig.add_axes([left, bot, width, h])
    axes(ax, (-1.03, 1.03), (-0.5, len(items) - 0.5), [-1, -0.5, 0, 0.5, 1])
    fig.text(
        0.017,
        bot + h + 0.054,
        [
            "A   Changing the input structure",
            "B   Holo minus apo, by overlap with the reference ligand",
        ][j],
        size=10.25,
        weight="bold",
    )
    ax.set_yticks(np.arange(len(items))[::-1])
    ax.set_yticklabels([a[0] for a in items], fontsize=9.3)
    if j:
        ax.set_xlabel("Difference in contact AP", labelpad=4)
    else:
        ax.set_xticklabels([])
        ax.spines["bottom"].set_visible(False)
    for i, (name, x, d, c) in enumerate(items):
        assert len(x) == int(d["n"]) and abs(np.mean(x) - float(d["value"])) < 1.0e-7, (
            name,
            len(x),
            np.mean(x),
            d,
        )
        assert abs(x).max() <= 1
        y = len(items) - 1 - i
        ax.scatter(
            x,
            y + rng.uniform(-0.232, 0.232, len(x)),
            color=c,
            alpha=0.27,
            s=8,
            lw=0,
            zorder=3,
        )
        dot(ax, d, y, c, "D")
save(fig, "3")
# Two views of the same aligned section through validation chain Q7WY78.
from scipy.spatial import cKDTree
import sys
import voidseek as void_cpu

raw = (base / "Q7WY78.pdb").read_text()
rows = [
    r
    for r in raw.splitlines()
    if r.startswith("ATOM  ") and r[76:78].strip() not in ("H", "D")
]
xyz = np.array([[float(l[i : i + 8]) for i in (30, 38, 46)] for l in rows])
ca = xyz[[r[12:16].strip() == "CA" for r in rows]]
tokens = void_cpu.points(xyz, max(24, round(len(ca) * 0.425)), np.eye(3), True)
origin = tokens[55]
a, b = ca[159], ca[271]
e = (b - a) / np.linalg.norm(b - a)
f = np.cross(e, a - origin)
f /= np.linalg.norm(f)
axes = np.stack([e, np.cross(f, e), f], axis=1)
pts = (xyz - origin) @ axes
t = (tokens - origin) @ axes
fig = plt.figure(figsize=(3.25, 1.73))
for j, label in enumerate(["Negative space", "Protein atoms"]):
    ax = fig.add_axes([0.008 + 0.54 * j, 0.156, 0.444, 0.79])
    ax.set_aspect("equal")
    ax.set_xlim(-13, 13)
    ax.set_ylim(-11.6, 11.6)
    ax.axis("off")
    ix = np.where(
        (abs(pts[:, 2]) < 2.15) & (np.abs(pts[:, 0]) < 14) & (abs(pts[:, 1]) < 13)
    )[0]
    ix = ix[pts[ix, 2].argsort()]
    palette = {"N": "#4E78AA", "O": "#D96C4D", "S": "#E5AA50", "C": "#839BAC"}
    for i in ix:
        c = palette.get(rows[i][76:78].strip(), "#839BAC")
        ax.add_patch(
            Circle(pts[i, :2], 1.38, fc=c if j else "#E0E8EC", ec="white", lw=0.22)
        )
    near = t[np.abs(t[:, 2]) < 1.85]
    if not j:
        ax.scatter(
            *near[:, :2].T, marker="D", s=15, fc=green, ec="white", lw=0.35, zorder=4
        )
        ax.scatter(0, 0, marker="D", s=23, fc=amber, ec="white", lw=0.6, zorder=5)
    else:
        ax.scatter(0, 0, marker="+", s=26, c=amber, lw=1.25, zorder=5)
    fig.text(
        0.23 + 0.54 * j,
        0.066,
        label,
        ha="center",
        va="center",
        size=8.2,
        weight="bold",
        color=green if not j else ink,
    )
fig.add_artist(
    FancyArrowPatch(
        (0.47, 0.535),
        (0.53, 0.535),
        transform=fig.transFigure,
        arrowstyle="<->",
        mutation_scale=7,
        lw=1,
        color=ink,
    )
)
save(fig, "TOC")
