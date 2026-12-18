"""Variation of contact AP with exposure of the reference contacts."""

from pathlib import Path
import csv
from collections import defaultdict
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("data")


def read(file):
    with (ROOT / file).open(newline="") as f:
        return list(csv.DictReader(f))


units = read("profiles38.csv")
exposure = {r["id"]: float(r["exposed480"]) for r in read("exposure40.csv")}
summaries = read("exposure_summary40.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.84))
fig.subplots_adjust(left=0.084, bottom=0.24, top=0.825, right=0.98, wspace=0.16)
ink, teal, grey = "#14354d", "#00786f", "#7892a6"
for j, (panel, name, ax) in enumerate(
    zip(("full", "BioLiP", "PocketWatch"), ("Original", "BioLiP", "PocketWatch"), axes)
):
    groups = defaultdict(list)
    for r in units:
        if r["panel"] == panel:
            groups[r["group"]].append([exposure[r["id"]] * 100, float(r["ap"])])
    pts = np.array([np.mean(g, 0) for g in groups.values()])
    bins = np.array_split(pts[pts[:, 0].argsort(kind="stable")], 3)
    means = np.array([g.mean(0) for g in bins])
    target = next(
        d
        for d in summaries
        if d["panel"] == panel and d["outcome"] == "ap" and d["variable"] == "exposed480"
    )
    np.testing.assert_allclose(means[[0, 2], 1], [float(target[k]) for k in ("bottom", "top")])
    ax.set(
        xlim=(-1, 51),
        ylim=(-0.026, 1.026),
        xticks=[0, 10, 20, 30, 40, 50],
        yticks=[0, 0.25, 0.50, 0.75, 1],
    )
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1"] if j == 0 else [])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#b7c6ce")
    ax.tick_params(labelsize=8, color="#a9b9c4", labelcolor=ink, length=2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e6eaee", linewidth=0.7)
    ax.scatter(*pts.T, color=grey, s=11, alpha=0.49, lw=0, clip_on=False)
    ax.plot(
        *means.T,
        color=teal,
        marker="D",
        markeredgecolor="white",
        markeredgewidth=0.8,
        ms=6,
        lw=1.7,
    )
    ax.text(
        0,
        1.115,
        "ABC"[j] + "   " + name,
        fontsize=10,
        color=ink,
        weight="bold",
        transform=ax.transAxes,
    )
    ax.text(
        0,
        1.022,
        "n = %d     ρ = %.2f" % (len(groups), float(target["rho"])),
        color=ink,
        fontsize=8.4,
        transform=ax.transAxes,
    )
    if j == 0:
        ax.set_ylabel("Contact AP", fontsize=9, color=ink)
        for uid, name, offset in (("P37001", "PagP", (8, 4)), ("Q3MHW7", "σ₂", (12, -8))):
            row = next(r for r in units if r["id"] == uid)
            assert len(groups[row["group"]]) == 1
            point = groups[row["group"]][0]
            ax.scatter(*point, s=25, edgecolor="white", linewidth=0.6, c="#aa4b1e", zorder=4)
            ax.annotate(
                name,
                point,
                xytext=offset,
                textcoords="offset points",
                color="#8e3617",
                fontsize=8,
                weight="bold",
                zorder=5,
            )
fig.text(
    0.53,
    0.062,
    "Mean exposure of annotated contact residues (%)",
    ha="center",
    fontsize=9.5,
    color=ink,
)
for ext in ("png", "svg"):
    fig.savefig("figures/Fig4." + ext, dpi=400, facecolor="white")
plt.close(fig)
