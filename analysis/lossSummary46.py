"""Paired supervision checks. One measurement per model and protein, averaged by group."""

import argparse
from pathlib import Path
from collections import defaultdict
import csv
import numpy as np

from geometrysummary45 import models

KINDS = ("priority", "probe", "anchor", "alpha")
KEYS = [kind + "_" + mode for kind in KINDS for mode in ("full", "static")]
SEEDS = ("mean", "117", "323", "733", "1559")


def paired(root):
    arms = {}
    group = {}
    for val in (False, True):
        table, info = models(root, val)
        assert not (table.keys() & arms.keys())
        arms.update(table)
        group.update(info)
    only = defaultdict(dict)
    with (root / "contact46.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            u, seed = row["u"], row["seed"]
            panel, cc, _ = group[u]
            assert panel == row["panel"] and seed in SEEDS
            if row["group"]:
                assert row["group"] == cc
            name = row["model"]
            k = ("priority-" if "-" not in name else "") + name
            key = k.replace("-", "_").replace("updated", "full")
            assert key in KEYS and (seed, key) not in only[u]
            only[u][seed, key] = [float(row[a]) for a in ("ap", "r32")]
    assert set(only) == set(arms) and len(arms) == 642
    assert all(len(values) == 40 for values in only.values())
    return arms, group, only


def compare(root):
    arms, group, only = paired(root)
    pairs = [(a + "_full", a + "_static") for a in KINDS]
    for k in ("full", "static", "gain"):
        for i, a in enumerate(KINDS):
            for b in KINDS[i + 1 :]:
                pairs.append((a + "_" + k, b + "_" + k))
    for panel in ("full", "restricted", "BioLiP", "PocketWatch", "validation"):
        bins = defaultdict(list)
        for u, (source, cc, flag) in group.items():
            if source == panel or (panel == "restricted" and source == "full" and flag == "1"):
                bins[cc].append(u)
        n = len(bins)
        assert (
            n
            == {
                "full": 150,
                "restricted": 54,
                "BioLiP": 92,
                "PocketWatch": 114,
                "validation": 100,
            }[panel]
        )
        draw = np.random.default_rng(4601).integers(n, size=(20000, n), dtype=np.int32)
        for j, metric in enumerate(("ap", "r32")):
            vec = {}
            for key in KEYS:
                rows = []
                for ids in bins.values():
                    rows.append(
                        np.mean(
                            [
                                [float(arms[u][key][metric])]
                                + [only[u][s, key][j] for s in SEEDS]
                                for u in ids
                            ],
                            axis=0,
                        )
                    )
                vec[key] = np.array(rows).T
                assert np.all((vec[key] >= 0) & (vec[key] <= 1))
            for k in KINDS:
                vec[k + "_gain"] = vec[k + "_full"] - vec[k + "_static"]
            for a, b in pairs:
                change = vec[a] - vec[b]
                contact = change[1]
                interaction = contact - change[0]
                lo, hi = np.quantile(contact[draw].mean(1), [0.025, 0.975])
                ilo, ihi = np.quantile(interaction[draw].mean(1), [0.025, 0.975])
                means = change[2:].mean(1)
                yield dict(
                    panel=panel,
                    n=n,
                    metric=metric,
                    left=a,
                    right=b,
                    a=vec[a][1].mean(),
                    b=vec[b][1].mean(),
                    delta=contact.mean(),
                    lo=lo,
                    hi=hi,
                    joint=change[0].mean(),
                    interaction=interaction.mean(),
                    ilo=ilo,
                    ihi=ihi,
                    wins=int((contact > 1e-9).sum()),
                    minimum=means.min(),
                    maximum=means.max(),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = list(compare(args.data))
    path = args.data / "supervision_summary46.csv"
    if args.write:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with path.open(newline="") as handle:
        expected = list(csv.DictReader(handle))
    assert len(expected) == len(rows) == 220
    for r, ref in zip(rows, expected):
        for key, value in r.items():
            if isinstance(value, str):
                assert value == ref[key]
            else:
                np.testing.assert_allclose(value, float(ref[key]), rtol=0, atol=1e-9)
        if r["metric"] == "ap" and r["panel"] != "restricted":
            print(
                r["panel"],
                r["left"],
                r["right"],
                *(
                    round(float(r[k]), 4)
                    for k in (
                        "a",
                        "b",
                        "delta",
                        "lo",
                        "hi",
                        "interaction",
                        "ilo",
                        "ihi",
                        "minimum",
                        "maximum",
                    )
                ),
            )
    print("PASS", len(rows), "comparisons")
