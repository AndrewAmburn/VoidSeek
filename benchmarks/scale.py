"""Time complete prediction processes, including startup and CSV output.

The input is a manifest of prepared chains with columns id, sha256, length.
Paths in the input directory must be <id>.pdb. No outcome labels are read.
Timing starts after all inputs have been copied and checked on local scratch.
"""

import argparse
import csv
import hashlib
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def inputs(args, folder, rows):
    for row in rows:
        key = row["id"]
        if not key.isalnum():
            raise ValueError("Expected an alphanumeric accession.")
        pdb = (args.input / (key + ".pdb")).read_bytes()
        if hashlib.sha256(pdb).hexdigest() != row["sha256"]:
            raise ValueError(f"Input has changed for {key}")
        (folder / (key + ".pdb")).write_bytes(pdb)


def measure(args, method, workers, folder, ds, rows, out):
    if method == "p2rank":
        cmd = [
            str(args.prank),
            "predict",
            str(ds),
            "-c",
            "alphafold",
            "-threads",
            str(workers),
            "-visualizations",
            "0",
            "-o",
            str(out),
        ]
    else:
        cmd = [
            sys.executable,
            str(ROOT / "batch.py"),
            str(folder),
            "--out",
            str(out),
            "--workers",
            str(workers),
            "--device",
            method,
            "--batch-size",
            str(args.batch_size),
        ]
    start = time.perf_counter()
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    seconds = time.perf_counter() - start
    if result.returncode:
        raise RuntimeError(result.stdout[-1800:])
    if method == "p2rank":
        found = {
            f.name.removesuffix("_residues.csv").removesuffix(".pdb")
            for f in out.glob("*_residues.csv")
            if f.stat().st_size
        }
        digest = ""
    else:
        found = {f.parent.name for f in out.glob("*/residues.csv") if f.stat().st_size}
        check = hashlib.sha256()
        for r in rows:
            with (out / r["id"] / "residues.csv").open() as f:
                reader = csv.DictReader(f)
                order = [int(rec["residue"]) for rec in reader]
            if sorted(order) != list(range(1, int(r["length"]) + 1)):
                raise ValueError(f"Incomplete residue scores for {r['id']}")
            check.update((r["id"] + " " + str(order[:32]) + "\n").encode())
        digest = check.hexdigest()
    expected = {r["id"] for r in rows}
    if expected != found:
        raise ValueError(
            f"Files for {len(found)}/{len(rows)} chains, e.g. {sorted(found ^ expected)[:3]}"
        )
    return seconds, digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--prank", type=Path, help="P2Rank launcher")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--batch-size", type=int, default=8)
    cli.add_argument("--sizes", type=int, nargs="+", default=[32, 256, 2048])
    cli.add_argument("--workers", type=int, nargs="+", default=[1, 6])
    cli.add_argument("--repeat", type=int, default=3)
    args = cli.parse_args()
    with args.manifest.open() as f:
        entries = list(csv.DictReader(f))
    if min([args.batch_size, args.repeat, *args.sizes, *args.workers]) < 1:
        cli.error("All counts must be positive.")
    if len({r["id"] for r in entries}) != len(entries) or max(args.sizes) > len(entries):
        cli.error("Provide enough distinct inputs.")
    with args.out.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "chains",
                "repeat",
                "method",
                "workers",
                "batch",
                "seconds",
                "chains_s",
                "rank_sha256",
            ]
        )
        for size in args.sizes:
            rows = entries[:size]
            with tempfile.TemporaryDirectory() as scratch:
                base = Path(scratch)
                folder = base / "chains"
                folder.mkdir()
                inputs(args, folder, rows)
                ds = base / "input.ds"
                ds.write_text("".join(str(p) + "\n" for p in sorted(folder.glob("*.pdb"))))
                for rep in range(1, args.repeat + 1):
                    jobs = [(args.device, w) for w in args.workers]
                    if args.prank:
                        jobs.extend(("p2rank", w) for w in args.workers)
                    random.Random(4410 + rep).shuffle(jobs)
                    for method, workers in jobs:
                        with tempfile.TemporaryDirectory(dir=scratch) as target:
                            out = Path(target) / "results"
                            sec, digest = measure(args, method, workers, folder, ds, rows, out)
                        batch = args.batch_size if method == "cuda" else ""
                        record = [size, rep, method, workers, batch, sec, size / sec, digest]
                        print(record[:-1], flush=True)
                        writer.writerow(record)
                        stream.flush()


if __name__ == "__main__":
    main()
