"""Summarize descriptive correlates of accuracy. Run with the public data directory."""

import sys, csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def summarize(root):
    exp = {r["id"]: r for r in read(root / "exposure40.csv")}
    blind = {r["id"]: r for r in read(root / "blind40.csv")}
    units = read(root / "profiles38.csv")
    baselines = {r["id"]: r for r in read(root / "proteins.csv")}
    for r in units:
        comp = baselines[r["id"]]
        assert abs(float(r["ap"]) - float(comp["cavity_ap"])) < 1e-8
        for key in ("static_ap", "outward_ap", "context_ap", "p2rank_ap", "zpocket_ap"):
            r[key] = comp[key]
    assert len(exp) == len(units) == len(blind) == 479
    rows = []
    for panel in ("full", "BioLiP", "PocketWatch"):
        groups = defaultdict(list)
        for row in units:
            if row["panel"] != panel:
                continue
            d = {**row, **exp[row["id"]], **blind[row["id"]]}
            groups[d["group"]].append(d)
        n = len(groups)

        def col(k, log=False):
            def val(d):
                v = float(d[k])
                return np.log2(v) if log else v

            return np.array([np.mean([val(d) for d in g]) for g in groups.values()])

        ix = np.random.default_rng(40402).integers(n, size=(20000, n))
        for prop in (
            "exposed480",
            "area480",
            "exposed120",
            "neighbors",
            "mean32",
            "pred_neighbors",
        ):
            x = col(prop)
            lo, hi = np.array_split(x.argsort(kind="stable"), 3)[::2]
            for target in (
                (
                    "ap",
                    "gain",
                    "static_ap",
                    "outward_ap",
                    "context_ap",
                    "p2rank_ap",
                    "zpocket_ap",
                )
                if prop == "exposed480"
                else ("ap", "gain")
            ):
                y = col(target)
                X = np.stack(
                    [
                        np.ones(n),
                        (x - x.mean()) / x.std(),
                        col("length", True),
                        col("prevalence", True),
                    ],
                    axis=1,
                )
                m = X[ix]
                mt = m.transpose(0, 2, 1)
                b = np.linalg.lstsq(X, y, rcond=None)[0][1]
                slopes = (np.linalg.pinv(mt @ m) @ (mt @ y[ix][..., None]))[:, 1, 0]
                l, h = np.quantile(slopes, [0.025, 0.975])
                rows.append(
                    dict(
                        panel=panel,
                        variable=prop,
                        outcome=target,
                        n=n,
                        rho=spearmanr(x, y)[0],
                        bottom=y[lo].mean(),
                        top=y[hi].mean(),
                        coef=b,
                        lo=l,
                        hi=h,
                        median=float(np.median(x)),
                    )
                )
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1])
    results = summarize(root)
    path = root / "exposure_summary40.csv"
    if "--write" in sys.argv:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(results)
    ref = read(path)
    assert len(ref) == len(results)
    for r, original in zip(results, ref):
        for k, v in r.items():
            if isinstance(v, str):
                assert v == original[k]
            else:
                np.testing.assert_allclose(v, float(original[k]), rtol=0, atol=1e-8)
        if r["variable"] in ("exposed480", "pred_neighbors", "mean32"):
            print(
                r["panel"],
                r["variable"],
                r["outcome"],
                *(round(r[k], 3) for k in ("rho", "bottom", "top", "coef", "lo", "hi")),
            )
    print("PASS", len(results), "associations")
