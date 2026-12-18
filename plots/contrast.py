"""Paired contrasts for the return path and location of a token."""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("data")


def records(name):
    with (ROOT / (name + ".csv")).open(newline="") as handle:
        return list(csv.DictReader(handle))


def estimate(rows, panel, **kw):
    hits = [
        row for row in rows if row["panel"] == panel and all(row[k] == v for k, v in kw.items())
    ]
    if len(hits) != 1:
        raise ValueError((panel, kw, len(hits)))
    r = hits[0]
    return float(r.get("value", r.get("delta"))), float(r["lo"]), float(r["hi"])


def draw():
    feedback = records("factorial_summary")
    depth = records("depth_summary40")
    geometry = records("geometry_summary45")
    random = records("cross_summary42")
    panels = [
        ("full", "Original", "150 groups"),
        ("BioLiP", "BioLiP", "92 proteins"),
        ("PocketWatch", "PocketWatch", "114 proteins"),
    ]
    ink, olive, slate = "#17354c", "#027a70", "#325f9d"
    with plt.rc_context(
        {
            **matplotlib.rcParamsDefault,
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "svg.hashsalt": "vs2",
        }
    ):
        fig = plt.figure(figsize=(7.15, 4.18))
        for y, text in [
            (0.826, "A    Updating cavity tokens"),
            (0.456, "B    Placing updated tokens in cavities"),
        ]:
            fig.text(0.015, y, text, weight="bold", size=10.2, color=ink)
        for j, (panel, title, count) in enumerate(panels):
            left = 0.314 + 0.231 * j
            fig.text(left + 0.075, 0.941, title, size=10, weight="bold", color=ink, ha="center")
            fig.text(left + 0.075, 0.897, count, size=8.6, color=ink, ha="center")
            top = [
                ("Static", estimate(feedback, panel, arch="compact", metric="feedback_cavity")),
                (
                    "Static + residue layer",
                    estimate(
                        depth,
                        panel,
                        first="full",
                        second="static_rr",
                        stratum="all",
                        metric="ap",
                    ),
                ),
                (
                    "Static, both with context",
                    estimate(feedback, panel, arch="context", metric="feedback_cavity"),
                ),
            ]
            bottom = [("Random cavity points", estimate(random, panel, contrast="updated_mm"))]
            for key, label in [
                ("probe", "1.4 Å probe centers"),
                ("anchor", "Nearest wall atoms"),
                ("alpha", "Evenly spaced Cα atoms"),
            ]:
                bottom.append(
                    (
                        label,
                        estimate(
                            geometry,
                            panel,
                            left="priority_full",
                            right=key + "_full",
                            metric="ap",
                        ),
                    )
                )
            for bottom_row, rows in enumerate((top, bottom)):
                color = slate if bottom_row else olive
                height = 0.078 * len(rows)
                ax = fig.add_axes([left, (0.126 if bottom_row else 0.567), 0.145, height])
                ax.set(
                    xlim=(-0.05, 0.235),
                    ylim=(-0.52, len(rows) - 0.48),
                    yticks=[],
                    xticks=[0, 0.1, 0.2],
                )
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.set_xticklabels(["0", "0.1", "0.2"])
                ax.tick_params(axis="x", length=0, labelsize=8.1, labelcolor=ink, pad=3)
                ax.axvline(0.20, color="#d9e3ea", lw=0.8)
                ax.axvline(0.10, color="#d9e3ea", lw=0.8)
                ax.axvline(0, color="#8195a5", lw=1)
                for i, (label, (point, lo, hi)) in enumerate(rows):
                    assert -0.05 < lo <= point <= hi < 0.235, (panel, label, lo, hi)
                    y = len(rows) - i - 1
                    if j == 0:
                        fig.text(
                            0.016,
                            ax.get_position().y0 + (y + 0.52) * height / (len(rows) + 0.04),
                            label,
                            color=ink,
                            fontsize=8.8,
                            va="center",
                        )
                    ax.plot([lo, hi], [y, y], color=color, lw=1.6, solid_capstyle="round")
                    ax.scatter(
                        point,
                        y,
                        s=34,
                        marker="s" if bottom_row else "o",
                        facecolor=color,
                        edgecolor="white",
                        lw=0.8,
                        zorder=3,
                    )
                    ax.text(
                        1.025,
                        y,
                        format(point, ".3f").replace("-", "−"),
                        va="center",
                        color=color,
                        fontsize=8.6,
                        weight="bold",
                        transform=ax.get_yaxis_transform(),
                    )
        fig.text(0.62, 0.026, "Difference in contact AP", size=9.7, color=ink, ha="center")
        for suffix in ("png", "svg"):
            fig.savefig(
                "figures/Fig2." + suffix,
                dpi=400,
                facecolor="white",
                metadata=({"Date": None} if suffix == "svg" else {}),
            )
        plt.close(fig)


draw()
