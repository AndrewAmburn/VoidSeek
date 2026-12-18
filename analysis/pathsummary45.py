"""Compute unweighted component means of spatial and graph similarities."""

from pathlib import Path
import csv
from collections import defaultdict
from statistics import mean
import sys


def table(data):
    def read(name):
        with (data / name).open(newline="") as f:
            return list(csv.DictReader(f))

    unit = {r["id"]: r for r in read("profiles38.csv")}
    rows = read("paths45.csv")
    assert len(unit) == 479 and len(rows) == len({(r["id"], r["model"]) for r in rows}) == 2395
    for panel in ("full", "BioLiP", "PocketWatch"):
        for name in ("updated", "probe-updated", "outward", "anchor-updated", "alpha-updated"):
            groups = defaultdict(list)
            for row in rows:
                if row["model"] == name and row["panel"] == panel:
                    meta = unit[row["id"]]
                    assert meta["panel"] == panel and int(row["positions"]) == int(
                        meta["tokens"]
                    )
                    groups[meta["group"]].append(row)
            assert len(groups) == {"full": 150, "BioLiP": 92, "PocketWatch": 114}[panel]
            yield dict(
                panel=panel,
                model=name,
                groups=len(groups),
                **{
                    key: mean(mean(float(r[key]) for r in group) for group in groups.values())
                    for key in (
                        "nearest",
                        "within1_5",
                        "within3",
                        "senders",
                        "sender_jaccard",
                        "clearance",
                    )
                },
            )


if __name__ == "__main__":
    data = Path(sys.argv[1])
    result = list(table(data))
    for r in result:
        print(r["panel"], r["model"], *(round(v, 3) for v in list(r.values())[3:]))
    path = data / "paths_summary45.csv"
    if "--write" in sys.argv[2:]:
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, result[0])
            writer.writeheader()
            writer.writerows(result)
    with path.open(newline="") as fh:
        expected = list(csv.DictReader(fh))
    assert len(expected) == len(result)
    for a, b in zip(result, expected):
        for key, value in a.items():
            assert (
                value == b[key] if isinstance(value, str) else abs(float(b[key]) - value) < 1e-7
            )
    print("PASS", len(result), "path summaries")
