"""Recalculate the central comparisons using only the accompanying tabulated results.
Python standard library. Run after extracting the ZIP.
"""

from pathlib import Path
from statistics import mean
from collections import defaultdict
import csv, hashlib

root = Path(__file__).resolve().parent
for line in (root / "SHA256SUMS").read_text().splitlines():
    h, k = line.split("  ", 1)
    assert hashlib.sha256((root / k).read_bytes()).hexdigest() == h, k


def read(k):
    with (root / "data" / (k + ".csv")).open() as h:
        return list(csv.DictReader(h))


def average(rows, value, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(value(r))
    return mean(mean(v) for v in groups.values())


def score(rows, k, unit="unit"):
    return average(rows, lambda r: float(r[k]), unit)


def paired(rows, k, j, unit="cc"):
    return average(rows, lambda r: float(r[k]) - float(r[j]), unit)


def output(name, values):
    print("  " + name, " ".join(f"{v:.3f}" for v in values))


p = read("proteins")
f = read("factorial")
g = read("positions")
s = read("split")
assert len(p) == len(g) == len(set(r["id"] for r in p)) == 479
assert len(f) == 958
assert len(s) == len(set(r["uniprot"] for r in s)) == 7534
assert len(set(r["component"] for r in s)) == 349
for panel, n in [
    ("full", 150),
    ("restricted", 54),
    ("BioLiP", 92),
    ("PocketWatch", 114),
]:
    rows = [
        r
        for r in p
        if r["panel"] == panel or (panel == "restricted" and r["restricted"] == "1")
    ]
    assert len({r["unit"] for r in rows}) == n
    print(panel, len(rows), "proteins", n, "units")
    for k in ["static", "cavity", "outward"]:
        metrics = ["ap", "recall32"] + (["hit3"] if rows[0][k + "_hit3"] else [])
        output(
            k + " " + ", ".join(metrics), [score(rows, k + "_" + j) for j in metrics]
        )
    output(
        "AP for cavity, context, zPocket, P2Rank",
        [score(rows, k + "_ap") for k in ("cavity", "context", "zpocket", "p2rank")],
    )
    if panel == "restricted":
        continue
    for k in ["compact", "context"]:
        t = [r for r in f if r["arch"] == k and r["panel"] == panel]
        assert len(t) == len(rows)
        if k == "compact":
            assert (
                abs(score(rows, "cavity_ap") - score(t, "cavity_updated", "cc"))
                < 1.0e-8
            )
            assert (
                abs(score(rows, "static_ap") - score(t, "cavity_static", "cc")) < 1.0e-8
            )
            assert (
                abs(score(rows, "outward_ap") - score(t, "outward_updated", "cc"))
                < 1.0e-8
            )
        output(
            k + " feedback, placement, interaction",
            [
                paired(t, "cavity_updated", "cavity_static"),
                paired(t, "cavity_updated", "outward_updated"),
                score(t, "interaction", "cc"),
            ],
        )
    t = [r for r in g if r["panel"] == panel]
    output(
        "prioritized minus resampled, updated and static",
        [paired(t, k, k + "_draw") for k in ("updated", "static")],
    )
    if panel == "BioLiP":
        output(
            "geometric ligand atom coverage",
            [score(t, k, "cc") for k in ("coverage", "coverage_draw")],
        )
    if panel != "full":
        strict = [r for r in rows if r["extra_keep"] == "1"]
        output(
            "placement, extended exclusion",
            [paired(strict, "cavity_ap", "outward_ap", "extra_group")],
        )
a = read("families")
assert len(set(r["family"] for r in a)) == 263
print("Matched structures")
for k in ["H1", "A2"]:
    d = [float(r[k + "_ap"]) - float(r["A1_ap"]) for r in a]
    output(k + " minus A1 signed, absolute", [mean(d), mean(map(abs, d))])
for group, op in [
    ("Greater in apo", lambda x: x > 0),
    ("Equal", lambda x: x == 0),
    ("Greater in holo", lambda x: x < 0),
]:
    b = [r for r in a if op(float(r["A1_fraction"]) - float(r["H1_fraction"]))]
    output(group + " (" + str(len(b)) + ")", [paired(b, "H1_ap", "A1_ap", "family")])
