"""Stream prepared chains to CPU workers or to one accelerator without padding."""

import os
import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from multiprocessing import get_context
from collections import deque

# Limit nested BLAS pools when running several graph builders.
if __name__ == "__main__":
    for name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[name] = "1"

import numpy as np
from voidseek import Predictor, featurize

_net = None


def prepare(task):
    global _net
    path, mode, experimental, accelerator = task
    raw = path.read_text()
    if accelerator:
        graph, sequence = featurize(raw, mode, experimental)
        return path, (graph, sequence)
    if _net is None or _net.mode != mode:
        _net = Predictor(mode)
    return path, _net.predict(raw, experimental)


def stream(tasks, workers, prefetch):
    if workers == 1:
        yield from map(prepare, tasks)
        return
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        queue = deque()
        for task in tasks:
            queue.append(pool.submit(prepare, task))
            if len(queue) >= prefetch:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


def predict_many(
    files, mode="updated", experimental=False, workers=1, device="cpu", batch_size=8
):
    """Yield (path, (sequence, logits, centers, token_xyz)) in file order."""
    if min(workers, batch_size) < 1:
        raise ValueError("workers and batch size must be positive")
    gpu = device != "cpu"
    tasks = ((p, mode, experimental, gpu) for p in files)
    data = stream(tasks, workers, 2 * max(workers, batch_size))
    if not gpu:
        yield from data
        return
    from accelerated import TorchEnsemble

    model = TorchEnsemble(mode, device)
    from itertools import islice

    while True:
        block = list(islice(data, batch_size))
        if not block:
            break
        paths, items = zip(*block)
        yield from zip(paths, model.forward(items))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--model", choices=("updated", "static", "outward"), default="updated"
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda", "torch-cpu"), default="cpu")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--experimental", action="store_true")
    args = p.parse_args()
    paths = sorted(
        set(
            x
            for x in args.folder.iterdir()
            if not x.name.startswith(".") and x.is_file() and x.suffix.lower() == ".pdb"
        )
    )
    if not paths:
        p.error("input directory has no PDB files")
    if len(set(x.stem for x in paths)) != len(paths):
        p.error("duplicate input file stems")
    args.out.mkdir(parents=True, exist_ok=False)
    t = time.perf_counter()
    with (args.out / "proteins.csv").open("w", newline="") as f:
        report = csv.writer(f)
        report.writerow(["input", "residues", "tokens", "centers"])
        for path, (seq, s, c, q) in predict_many(
            paths,
            args.model,
            args.experimental,
            args.workers,
            args.device,
            args.batch_size,
        ):
            folder = args.out / path.stem
            folder.mkdir()
            with (folder / "residues.csv").open("w", newline="") as h:
                w = csv.writer(h)
                w.writerow(["rank", "residue", "aa", "contact_logit"])
                for rank, i in enumerate(np.argsort(-s, kind="stable"), 1):
                    w.writerow([rank, i + 1, seq[i], s[i]])
            np.savetxt(
                folder / "centers.csv",
                c,
                fmt="%.5f",
                delimiter=",",
                header="x,y,z",
                comments="",
            )
            report.writerow([path.name, len(seq), len(q), len(c)])
    print(f"Completed {len(paths)} chains in {time.perf_counter()-t:.3f} s after setup")


if __name__ == "__main__":
    main()
