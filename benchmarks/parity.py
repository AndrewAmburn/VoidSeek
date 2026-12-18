"""Compare the ordered top 32, membership, logits and centers across backends.

Use the same inputs as scale.py. No labels are needed.
"""

import argparse
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np
from scale import inputs
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batch import predict_many


def compare(a, b):
    xa, ca = a
    xb, cb = b
    assert xa.shape == xb.shape and np.isfinite(xa).all() and np.isfinite(xb).all()
    ia = np.argsort(-xa, kind="stable")[:32]
    ib = np.argsort(-xb, kind="stable")[:32]
    ranks = np.flatnonzero(ia != ib)
    centers = np.max(np.abs(ca - cb)) if ca.shape == cb.shape and ca.size else None
    return dict(
        max_logit_error=float(np.max(np.abs(xa - xb))),
        max_center_error=centers,
        moved=len(ranks),
        replaced=len(set(ia) - set(ib)),
        positions=" ".join(map(str, ranks + 1)),
        cpu_ids=" ".join(map(str, ia[ranks] + 1)),
        gpu_ids=" ".join(map(str, ib[ranks] + 1)),
        cpu_gap=max(
            (abs(float(xa[i]) - float(xa[j])) for i, j in zip(ia[ranks], ib[ranks])),
            default=0.0,
        ),
    )


def ranks(results, rows):
    digest = hashlib.sha256()
    for row in rows:
        name = row["id"]
        s = results[name][0]
        assert len(s) == int(row["length"])
        ids = (np.argsort(-s, kind="stable")[:32] + 1).tolist()
        digest.update((name + " " + str(ids) + "\n").encode())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    with args.manifest.open() as f:
        rows = list(csv.DictReader(f))
    with tempfile.TemporaryDirectory() as tmp:
        inputs(args, Path(tmp), rows)
        paths = sorted(Path(tmp).glob("*.pdb"))
        results = []
        for device in ("cpu", "cuda"):
            result = {
                p.stem: (s, c)
                for p, (_, s, c, _) in predict_many(
                    paths, device=device, workers=args.workers, batch_size=args.batch_size
                )
            }
            print(device, len(result), ranks(result, rows), flush=True)
            results.append(result)
        values = [dict(id=k, **compare(a, results[1][k])) for k, a in results[0].items()]
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    print(
        "order changes",
        sum(r["moved"] > 0 for r in values),
        "set changes",
        sum(r["replaced"] > 0 for r in values),
        "max logit difference",
        max(r["max_logit_error"] for r in values),
    )


if __name__ == "__main__":
    main()
