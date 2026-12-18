"""Compare jointly supervised networks at fixed edges and token locations."""

from collections import defaultdict
import argparse
import csv
from pathlib import Path
import numpy as np
from lossSummary46 import paired, SEEDS


def compare(root):
    _, group, _ = paired(root)
    previous = defaultdict(dict)
    for fname in ("depth40.csv", "validation40.csv"):
        with (root / fname).open(newline="") as stream:
            for r in csv.DictReader(stream):
                if r["model"] not in ("full", "static"):
                    continue
                key = (r["seed"], "priority_" + r["model"])
                assert key not in previous[r["u"]]
                previous[r["u"]][key] = [float(r[m]) for m in ("ap", "r32")]
    assert set(previous) == set(group) and all(len(v) == 10 for v in previous.values())
    table = defaultdict(dict)
    with (root / "sources48.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            u, model, seed = r["u"], r["model"], r["seed"]
            panel, cc, _ = group[u]
            assert panel == r["panel"] and seed in SEEDS and r["group"] in ("", cc)
            assert (model, seed) not in table[u]
            table[u][model, seed] = [float(r[m]) for m in ("ap", "r32")]
    assert set(group) == set(table)
    assert all(len(rows) == 20 for rows in table.values())
    for u, rows in table.items():
        for s in SEEDS:
            rows["static", s] = previous[u][s, "priority_static"]
            rows["prior", s] = previous[u][s, "priority_full"]
    pairs = [
        ("full", "prior"),
        ("full", "static"),
        ("full", "edge"),
        ("full", "packing"),
        ("full", "initial"),
        ("initial", "packing"),
        ("initial", "edge"),
        ("packing", "edge"),
        ("edge", "static"),
        ("packing", "static"),
        ("initial", "static"),
    ]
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
        idx = np.random.default_rng(4801).integers(n, size=(20000, n), dtype=np.int32)
        for j, metric in enumerate(("ap", "r32")):
            vec = {}
            for name in ("edge", "packing", "initial", "full", "static", "prior"):
                vec[name] = np.stack(
                    [
                        np.mean([[table[u][name, s][j] for s in SEEDS] for u in ids], axis=0)
                        for ids in bins.values()
                    ]
                ).T
                assert np.all((vec[name] >= 0) & (vec[name] <= 1))
            for a, b in pairs:
                changes = vec[a] - vec[b]
                d = changes[0]
                lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
                means = changes[1:].mean(1)
                yield dict(
                    panel=panel,
                    n=n,
                    metric=metric,
                    left=a,
                    right=b,
                    a=vec[a][0].mean(),
                    b=vec[b][0].mean(),
                    delta=d.mean(),
                    lo=lo,
                    hi=hi,
                    wins=int((d > 1e-9).sum()),
                    minimum=means.min(),
                    maximum=means.max(),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = list(compare(args.data))
    path = args.data / "sources_summary48.csv"
    if args.write:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with path.open(newline="") as handle:
        expected = list(csv.DictReader(handle))
    assert len(expected) == len(rows) == 110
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
                    for k in ("a", "b", "delta", "lo", "hi", "minimum", "maximum")
                ),
            )
    print("PASS", len(rows), "comparisons")
