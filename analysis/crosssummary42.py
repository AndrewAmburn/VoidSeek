"""Evaluate two training rules crossed with two test rules on the same chains.
The eight random permutations are repeated measurements, never bootstrap units.
"""

from collections import defaultdict
from pathlib import Path
import csv
import sys
import numpy as np


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(root):
    # Priority-trained results at the original and perturbed positions.
    prior = {r["u"]: r for r in read(root / "clearance38_detail.csv")}
    first = {
        (r["u"], r["model"]): r for r in read(root / "shuffle41.csv") if r["seed"] == "mean"
    }
    index = {r["id"]: r for r in read(root / "profiles38.csv")}
    variants = read(root / "cross42.csv")
    assert len(variants) == 479 * 9 * 2 and len(prior) == len(index) == 479
    scores = {(r["u"], r["model"], int(r["draw"])): float(r["ap"]) for r in variants}
    assert len(scores) == len(variants)
    for key, r in first.items():
        np.testing.assert_allclose(float(r["ap"]), scores[key + (1,)], atol=1e-7, rtol=0)
    results = []
    for panel in ("full", "restricted", "BioLiP", "PocketWatch"):
        units = defaultdict(list)
        for u, row in index.items():
            include = row["panel"] == panel or (
                panel == "restricted" and row["panel"] == "full" and row["restricted"] == "1"
            )
            if not include:
                continue
            v = []
            for variant, alias in [("full", "updated"), ("static", "static")]:
                v.extend(
                    [
                        float(prior[u][alias]),
                        float(prior[u][alias + "_draw"]),
                        scores[u, variant, 0],
                        np.mean([scores[u, variant, i] for i in range(1, 9)]),
                    ]
                )
            units[row["group"]].append(v)
        means = np.array([np.mean(x, 0) for x in units.values()])
        n = len(means)
        samples = np.random.default_rng(4201).integers(n, size=(20000, n))
        # Column order within each state is training/test PP, PR, RP, RR.
        for label, a, b in [
            ("updated_mm", 0, 3),
            ("static_mm", 4, 7),
            ("updated_random_train", 2, 3),
            ("updated_priority_train", 0, 1),
            ("updated_test_priority", 0, 2),
            ("updated_test_random", 1, 3),
            ("static_random_train", 6, 7),
            ("static_priority_train", 4, 5),
            ("feedback_random", 3, 7),
            ("feedback_priority", 0, 4),
            ("feedback_random_priority", 2, 6),
        ]:
            delta = means[:, a] - means[:, b]
            l, h = np.quantile(delta[samples].mean(1), [0.025, 0.975])
            results.append(
                dict(
                    panel=panel,
                    n=n,
                    contrast=label,
                    a=means[:, a].mean(),
                    b=means[:, b].mean(),
                    delta=delta.mean(),
                    lo=l,
                    hi=h,
                    wins=int((delta > 1e-9).sum()),
                )
            )
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = summarize(root)
    path = root / "cross_summary42.csv"
    if "--write" in sys.argv:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    stored = read(path)
    assert len(stored) == len(rows)
    for r, s in zip(rows, stored):
        for k, v in r.items():
            if isinstance(v, str):
                assert v == s[k]
            else:
                np.testing.assert_allclose(v, float(s[k]), rtol=0, atol=1e-9)
        if r["panel"] != "restricted" and r["contrast"] in (
            "updated_mm",
            "updated_random_train",
            "feedback_random",
            "updated_test_priority",
        ):
            print(
                r["panel"],
                r["contrast"],
                *(round(r[k], 4) for k in ("a", "b", "delta", "lo", "hi")),
            )
    print("PASS", len(rows), "train/test comparisons")
