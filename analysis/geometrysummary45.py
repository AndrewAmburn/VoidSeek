"""Compare token locations and feedback on identical proteins with paired resampling."""

from pathlib import Path
import argparse
from collections import defaultdict
import csv

import numpy as np


def models(root, validation=False):
    """Map each protein to its ensemble measurements, checking the join."""
    table = defaultdict(dict)
    info = {}
    for kind, fname in [
        ("priority", "validation40" if validation else "depth40"),
        ("alpha", "alphaval43" if validation else "alpha43"),
        ("probe", "probeval43" if validation else "probe43"),
        ("anchor", "anchorval43" if validation else "anchor43"),
    ]:
        with (root / (fname + ".csv")).open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("seed", "mean") != "mean" or row["model"] not in ("static", "full"):
                    continue
                uid = row["u"]
                if kind == "priority":
                    record = (
                        row.get("panel", "validation"),
                        row["group"],
                        row.get("restricted", "0"),
                    )
                    assert info.setdefault(uid, record) == record
                elif validation:
                    assert row["group"] == info[uid][1]
                else:
                    assert row["panel"] == info[uid][0] and row["placement"] == kind
                key = kind + "_" + row["model"]
                assert key not in table[uid]
                table[uid][key] = row
    assert len(table) == (163 if validation else 479)
    assert all(len(x) == 8 for x in table.values())
    return table, info


def compare(root):
    # The difference of two within-location effects tests whether a particular
    # placement amplifies the benefit of feedback. Keep both terms paired.
    comparisons = []
    for name in ("priority", "probe", "anchor", "alpha"):
        comparisons.append((name + "_full", name + "_static"))
    for name in ("probe", "anchor", "alpha"):
        for mode in ("full", "static", "gain"):
            comparisons.append(("priority_" + mode, name + "_" + mode))
    comparisons.append(("probe_full", "anchor_full"))
    comparisons.extend(
        [
            ("probe_full", "alpha_full"),
            ("anchor_full", "alpha_full"),
            ("probe_static", "anchor_static"),
            ("probe_gain", "anchor_gain"),
            ("probe_gain", "alpha_gain"),
        ]
    )
    for validation in (False, True):
        table, info = models(root, validation)
        for panel in (
            ["validation"] if validation else ["full", "restricted", "BioLiP", "PocketWatch"]
        ):
            groups = defaultdict(list)
            for uid, (source, group, restricted) in info.items():
                if source == panel or (
                    panel == "restricted" and source == "full" and restricted == "1"
                ):
                    groups[group].append(table[uid])
            n = len(groups)
            idx = np.random.default_rng(4301).integers(n, size=(20000, n), dtype=np.int32)
            for metric in ["ap", "r32", "hit3"]:
                if panel == "PocketWatch" and metric == "hit3":
                    continue
                means = {}
                for name in ("priority", "probe", "anchor", "alpha"):
                    for mode in ("full", "static"):
                        key = name + "_" + mode
                        means[key] = np.array(
                            [
                                np.mean([float(row[key][metric]) for row in group])
                                for group in groups.values()
                            ]
                        )
                        assert np.all((means[key] >= 0) & (means[key] <= 1))
                    means[name + "_gain"] = means[name + "_full"] - means[name + "_static"]
                for left, right in comparisons:
                    d = means[left] - means[right]
                    low, high = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
                    yield dict(
                        panel=panel,
                        n=n,
                        metric=metric,
                        left=left,
                        right=right,
                        a=means[left].mean(),
                        b=means[right].mean(),
                        delta=d.mean(),
                        lo=low,
                        hi=high,
                        wins=int((d > 1e-9).sum()),
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = list(compare(args.data))
    path = args.data / "geometry_summary45.csv"
    if args.write:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with path.open(newline="") as handle:
        expected = list(csv.DictReader(handle))
    assert len(expected) == len(rows) == 266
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
                *(round(float(r[k]), 4) for k in ("a", "b", "delta", "lo", "hi")),
            )
    print("PASS", len(rows), "comparisons")
