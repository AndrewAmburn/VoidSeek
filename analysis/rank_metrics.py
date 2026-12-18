"""Recompute compact-model outcomes directly from ranked contact positions.

Only positive ranks and their tied threshold boundaries are needed for AP.
This is independent of the training code and uses the Python standard library.
"""

import argparse
import csv
import math
from pathlib import Path
from collections import Counter


def read(path, key):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    table = {key(r): r for r in rows}
    if len(table) != len(rows):
        raise ValueError(f"Duplicate rows in {path}")
    return table


def ap_from_ranks(ranks, ends, length):
    """AP = sum over thresholds of precision times recall gained."""
    if not ranks or len(ends) != len(ranks) or sorted(set(ranks)) != ranks:
        raise ValueError("Expected ordered distinct ranks and one boundary per positive")
    previous = 0
    for rank, end in zip(ranks, ends):
        if (
            not 1 <= rank <= end <= length
            or end < previous
            or (rank <= previous and end != previous)
        ):
            raise ValueError("Inconsistent rank or tie boundary")
        previous = end
    n = 0
    total = 0
    for boundary, count in Counter(ends).items():
        n += count
        total += count * n / boundary
    return total / n


def verify(root):
    models = {"updated": "cavity", "static": "static", "outward": "outward"}
    base = read(root / "proteins.csv", lambda r: r["id"])
    profile = read(root / "profiles38.csv", lambda r: r["id"])
    ranks = read(root / "ranks45.csv", lambda r: (r["id"], r["model"]))
    precision = read(root / "precision45.csv", lambda r: r["source"])
    reference = {}
    for u, row in base.items():
        for name, prefix in models.items():
            reference[u, name] = tuple(row[f"{prefix}_{k}"] for k in ("ap", "recall32", "hit3"))
    for place in ("anchor", "alpha", "probe"):
        values = read(root / (place + "43.csv"), lambda r: (r["u"], r["model"]))
        for (uid, variant), row in values.items():
            key = place + "-" + {"static": "static", "full": "updated"}[variant]
            reference[uid, key] = tuple(row[k] for k in ("ap", "r32", "hit3"))
    if len(ranks) != 479 * 9 or set(ranks) != set(reference):
        raise ValueError("Missing or unexpected predictions")
    counts = Counter()
    differences = {}
    worst = Counter()
    inputs = {}
    for key, row in ranks.items():
        uid = key[0]
        n = int(row["evaluated"])
        positives = list(map(int, row["ranks"].split()))
        ends = list(map(int, row["ends"].split()))
        distances = list(map(float, row["distances"].split()))
        if (
            n != int(profile[uid]["evaluated"])
            or len(positives) != int(profile[uid]["positive"])
            or row["panel"] != profile[uid]["panel"]
            or inputs.setdefault(uid, row["input_sha256"]) != row["input_sha256"]
        ):
            raise ValueError(f"Inconsistent chain or mask at {key}")
        if len(distances) > 3 or any(d < 0 or not math.isfinite(d) for d in distances):
            raise ValueError(f"Invalid center distances for {key}")
        ap = ap_from_ranks(positives, ends, n)
        recall = sum(rank <= 32 for rank in positives) / len(positives)
        hit = "" if row["panel"] == "PocketWatch" else float(any(d < 5 for d in distances))
        for metric, value, expected in zip(
            ("AP", "R32", "H3"), (ap, recall, hit), reference[key]
        ):
            if value == "" and expected == "":
                continue
            error = abs(float(value) - float(expected))
            if not math.isfinite(error):
                raise ValueError(f"Nonfinite {metric} for {key}")
            counts[metric] += 1
            if error > worst[metric]:
                worst[metric] = error
            if error > 1e-7:
                differences[key, metric] = error
                if metric != "AP" or key != ("P40120", "updated"):
                    raise ValueError(f"Unexpected difference for {key}, {metric}")
                # One contact moved a single rank in a low-scoring pair. Verify
                # both the archived and re-evaluated positions, without rounding AP.
                for record in precision.values():
                    frozen = list(map(int, record["ranks"].split()))
                    limits = list(map(int, record["ends"].split()))
                    changed = [(x, y) for x, y in zip(frozen, positives) if x != y]
                    if (
                        (record["id"], record["model"]) != key
                        or changed != [(246, 245)]
                        or len(frozen) != len(positives)
                    ):
                        raise ValueError("Position change differs from the audit")
                    if not math.isclose(
                        ap_from_ranks(frozen, limits, n),
                        float(expected),
                        abs_tol=1e-12,
                        rel_tol=0,
                    ):
                        raise ValueError("Frozen AP cannot be reproduced")
                print("Verified single-rank change", key, value, expected)
    print("Checked", dict(counts), "largest absolute errors", dict(worst))
    if (
        counts != {"AP": 4311, "R32": 4311, "H3": 3285}
        or len(differences) != 1
        or set(precision) != {"archived", "local"}
        or not math.isclose(worst["AP"], 15 / (17 * 245 * 246), rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError("Disagreement with stored outcomes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    verify(parser.parse_args().data)
