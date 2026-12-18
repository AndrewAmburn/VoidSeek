"""Residue ranks for the two percentile examples, drawn without protein structures."""

from pathlib import Path
import csv, numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

X = Path("data")
data = list(csv.DictReader(open(X / "examples38.csv")))
fig, axs = plt.subplots(2, 1, figsize=(7.03, 3.55))
fig.subplots_adjust(left=0.085, right=0.965, top=0.87, bottom=0.16, hspace=1.05)
for j, (ax, u, title) in enumerate(
    zip(
        axs,
        ["P37001", "Q3MHW7"],
        [
            "A    PagP   ·   3GP6, chain A   ·   SDS",
            "B    σ₂ receptor   ·   7M96, chain D   ·   YTD",
        ],
    )
):
    rows = [r for r in data if r["id"] == u]
    r = np.array([int(v["rank"]) for v in rows])
    n = int(rows[0]["length"])
    ax.axvspan(0.5, 32.5, fc="#d5eae7")
    ax.axvline(32.5, c="#00776b", ls="--", lw=1.2)
    for v in r:
        ax.vlines(v, 0.06, 0.86, color="#00776b" if v < 33 else "#ba5017", lw=1.7)
    ax.set(xlim=(0.5, 190), ylim=(0, 1), yticks=[], xticks=[1, 32, 64, 96, 128, 160, n])
    for edge in ("left", "right", "top"):
        ax.spines[edge].set_visible(False)
    ax.spines["bottom"].set_color("#A4B3C0")
    ax.tick_params(
        axis="x", labelsize=8, color="#708599", labelcolor="#18354a", length=3
    )
    ax.text(
        0,
        1.14,
        title,
        fontsize=10,
        weight="bold",
        transform=ax.transAxes,
        color="#18354a",
    )
    ax.text(
        1,
        1.14,
        "%d of %d in the top 32" % ((r <= 32).sum(), len(r)),
        transform=ax.transAxes,
        fontsize=9,
        ha="right",
        color="#00776b",
        weight="bold",
    )
axs[1].set_xlabel("Rank among all residues", color="#18354a", fontsize=9.5)
for ext in ["png", "svg"]:
    fig.savefig("figures/FigS2." + ext, dpi=400, facecolor="white")
