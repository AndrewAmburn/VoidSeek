"""Paired group summaries of the priority and clearance-matched sampling with four common seeds.
Usage: python depthsummary40.py path/to/data [--write].
Uses only NumPy. Conditional, descriptive intervals; all model comparisons preserve groups.
"""

import argparse
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np

PAIRS = (
    ("full", "random_full"),
    ("static", "random_static"),
    ("random_full", "random_static"),
)
SEEDS = ("117", "323", "733", "1559")
PANELS = ("full", "restricted", "BioLiP", "PocketWatch", "validation")


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def paired(groups, a, b, key, index):
    first, second, deltas = [], [], []
    for values in groups.values():

        def aggregate(model, seed):
            return np.mean([float(v[model, seed][key]) for v in values])

        first.append(aggregate(a, "mean"))
        second.append(aggregate(b, "mean"))
        if key == "ap":
            deltas.append([aggregate(a, s) - aggregate(b, s) for s in SEEDS])
    change = np.subtract(first, second)
    low, high = np.quantile(change[index].mean(1), [0.025, 0.975])
    return dict(
        metric=key,
        first=a,
        second=b,
        left=np.mean(first),
        right=np.mean(second),
        delta=change.mean(),
        lo=low,
        hi=high,
        wins=int((change > 1e-9).sum()),
        **{f"diff{s}": v for s, v in zip(SEEDS, np.mean(deltas, 0) if deltas else [])},
    )


def calculate(root):
    def join(fixed, random):
        base = [r for r in read(root / fixed) if r["model"] in ("full", "static")]
        other = read(root / random)
        assert len(base) == len(other)
        return base + [dict(r, model="random_" + r["model"]) for r in other]

    rows = join("depth40.csv", "shuffle41.csv")
    val = join("validation40.csv", "validation41.csv")
    assert len(rows) == 479 * 20 and len(val) == 163 * 20
    units = defaultdict(dict)
    for r in rows + val:
        u = (r.get("panel", "validation"), r["u"])
        k = r["model"], r["seed"]
        assert k not in units[u] and 0 <= float(r["ap"]) <= 1
        units[u][k] = r
    assert len(units) == 642 and all(len(v) == 20 for v in units.values())
    out = []
    for panel, n in zip(PANELS, (150, 54, 92, 114, 100)):
        groups = defaultdict(list)
        for (p, u), values in units.items():
            row = values["full", "mean"]
            if p == panel or (
                panel == "restricted" and p == "full" and row["restricted"] == "1"
            ):
                groups[row["group"]].append(values)
        assert len(groups) == n, (panel, len(groups))
        strata = {"all": groups}
        if panel not in ("restricted", "validation"):
            packing = {
                k: np.mean([float(v["full", "mean"]["packing"]) for v in vs])
                for k, vs in groups.items()
            }
            mid = np.median(list(packing.values()))
            for name, above in (("low", False), ("high", True)):
                strata[name] = {
                    k: vs for k, vs in groups.items() if (packing[k] > mid) == above
                }
        for band, g in strata.items():
            index = np.random.default_rng(40401).integers(len(g), size=(20000, len(g)))
            for a, b in PAIRS:
                for key in ("ap", "r32", "hit3"):
                    if band != "all" and key != "ap":
                        continue
                    if panel == "PocketWatch" and key == "hit3":
                        continue
                    out.append(
                        dict(
                            panel=panel,
                            stratum=band,
                            n=len(g),
                            chains=sum(map(len, g.values())),
                            cut=mid if band != "all" else "",
                            **paired(g, a, b, key, index),
                        )
                    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    results = calculate(args.data)
    path = args.data / "sampling_summary41.csv"
    if args.write:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    reference = read(path)
    assert len(reference) == len(results)
    for a, b in zip(results, reference):
        for k, v in a.items():
            if isinstance(v, str):
                assert v == b[k]
            else:
                np.testing.assert_allclose(v, float(b[k]), rtol=0, atol=1e-10)
        if a["metric"] == "ap" and a["stratum"] == "all":
            print(
                a["panel"],
                a["first"],
                a["second"],
                *(round(a[k], 4) for k in ("left", "right", "delta", "lo", "hi")),
            )
    print("PASS", len(reference), "paired sampling comparisons")
