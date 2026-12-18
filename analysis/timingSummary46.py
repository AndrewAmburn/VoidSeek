"""Summarize timed runs and test within-configuration rank agreement."""

import argparse
import csv
from pathlib import Path
from collections import defaultdict
from statistics import median
import math
import hashlib


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def compare(root):
    chains = records(root / "scaling44.csv")
    assert len(chains) == len(set(r["id"] for r in chains)) == 2048
    assert all(len(r["sha256"]) == 64 and 40 <= int(r["length"]) <= 2500 for r in chains)
    keys = [r["id"] for r in chains]
    assert keys == sorted(
        keys, key=lambda k: hashlib.sha256(("size44/" + k).encode()).hexdigest()
    )
    timings = defaultdict(list)
    for name in ("cpu44", "gpu44"):
        for r in records(root / (name + ".csv")):
            n = int(r["chains"])
            assert n in (32, 256, 2048)
            sec = float(r["seconds"])
            assert sec > 0 and math.isclose(float(r["chains_s"]), n / sec)
            mode = r["method"]
            assert r["batch"] == ("8" if mode == "cuda" else "")
            assert len(r["rank_sha256"]) == (0 if mode == "p2rank" else 64)
            timings[n, mode, int(r["workers"])].append(r)
    assert len(timings) == 15
    for n in (32, 256, 2048):
        cpu = timings[n, "cpu", 6]
        digest = cpu[0]["rank_sha256"]
        for mode, workers in [
            ("cpu", 1),
            ("p2rank", 1),
            ("cpu", 6),
            ("p2rank", 6),
            ("cuda", 6),
        ]:
            trials = timings[n, mode, workers]
            assert len(trials) == 3 and len(set(r["repeat"] for r in trials)) == 3
            assert len(set(r["rank_sha256"] for r in trials)) == 1
            times = [float(r["seconds"]) for r in trials]
            rate = n / median(times)
            match = "" if mode == "p2rank" else int(trials[0]["rank_sha256"] == digest)
            yield dict(
                chains=n,
                method=mode,
                workers=workers,
                median=median(times),
                lo=min(times),
                hi=max(times),
                throughput=rate,
                top32_sha_match=match,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = list(compare(args.data))
    output = args.data / "timing_summary46.csv"
    if args.write:
        with output.open("w", newline="") as stream:
            dest = csv.DictWriter(stream, list(rows[0]))
            dest.writeheader()
            dest.writerows(rows)
    saved = records(output)
    assert len(saved) == len(rows)
    for r, s in zip(rows, saved):
        assert all(str(v) == s[k] for k, v in r.items())
        print(
            r["chains"],
            r["method"],
            r["workers"],
            round(r["median"], 3),
            round(r["throughput"], 3),
            r["top32_sha_match"],
        )
    print("PASS", len(rows), "configurations, three trials each")
