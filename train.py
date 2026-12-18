"""Fit a structure-only Voidseek ensemble on prepared, labeled chains.

See TRAINING.md for the input schema. This reference implementation keeps the
graphs in host memory and moves only a disjoint batch onto the selected device.
"""

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
import torch

from accelerated import pack
from network import Voidseek, objective
from voidseek import PLACEMENTS, uses_static_return, featurize


@dataclass
class Example:
    key: str
    group: str
    sequence: str
    graph: SimpleNamespace
    labels: dict


def load_example(row, root, placement, contact_only=False):
    key = row["id"]
    if row["source"] not in ("experimental", "predicted"):
        raise ValueError(f"{key}: expected experimental or predicted")
    graph, seq = featurize(
        (root / row["pdb"]).read_text(), placement, row["source"] == "experimental"
    )
    with np.load(root / row["labels"], allow_pickle=False) as data:
        if str(data["sequence"]) != seq:
            raise ValueError(f"{key}: label sequence does not match structure")
        y, known = data["contact"], data["known"]
        for field in (y, known):
            if field.shape != (len(seq),) or not np.isin(field, (0, 1)).all():
                raise ValueError(f"{key}: contact and known must be binary vectors")
        if not np.any(known) or not np.any(y.astype(bool) & known.astype(bool)):
            raise ValueError(f"{key}: no labeled contacts")
        if contact_only:
            labels = dict(y=y.astype(np.float32), known=known.astype(np.float32), q=graph.q)
            return Example(key, row["group"], seq, graph, labels)
        centers = data["centers"].astype(np.float32)
        atoms = data["ligand_atoms"].astype(np.float32)
        for xyz in (centers, atoms):
            if (
                xyz.ndim != 2
                or xyz.shape[1] != 3
                or len(xyz) == 0
                or not np.isfinite(xyz).all()
            ):
                raise ValueError(f"{key}: expected a nonempty, finite coordinate array")
    # These distances define supervision. They are never added to graph features.
    labels = dict(
        y=y.astype(np.float32),
        known=known.astype(np.float32),
        q=graph.q,
        true=centers[cKDTree(centers).query(graph.q)[1]],
        near=cKDTree(atoms).query(graph.q)[0].astype(np.float32),
    )
    return Example(key, row["group"], seq, graph, labels)


def load_splits(manifest, placement, contact_only=False):
    parts = {"train": [], "validation": []}
    seen, origins = set(), {}
    with manifest.open(newline="") as source:
        reader = csv.DictReader(source)
        required = {"id", "group", "split", "source", "pdb", "labels"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Missing columns. See TRAINING.md.")
        for row in reader:
            if any(not (row[k] or "").strip() for k in required):
                raise ValueError("Blank field in manifest")
            key, group, split = row["id"], row["group"], row["split"]
            if split not in parts or key in seen:
                raise ValueError(f"{key}: duplicate id or unsupported split")
            seen.add(key)
            ex = load_example(row, manifest.parent, placement, contact_only)
            for name, identity in [("group", group), ("sequence", ex.sequence)]:
                if origins.setdefault((name, identity), split) != split:
                    raise ValueError(f"{key}: {name} crosses the split")
            parts[split].append(ex)
    if not all(parts.values()):
        raise ValueError("Provide both train and validation examples")
    return parts["train"], parts["validation"]


def training_stats(train, device):
    """Sample SD across nodes, computed exclusively from training graphs."""
    result = {}
    for k, field in [("C", "cf"), ("Z", "z")]:
        values = np.concatenate([getattr(ex.graph, field) for ex in train])
        sd, mean = torch.std_mean(torch.as_tensor(values, device=device), dim=0)
        result[k + "mu"] = mean
        result[k + "sd"] = sd
    return result


def batch(items, stats, device):
    graph = pack([ex.graph for ex in items], device, stats)

    def index(k):
        counts = [len(ex.labels[k]) for ex in items]
        return torch.as_tensor(np.repeat(np.arange(len(items)), counts), device=device)

    target = SimpleNamespace(n=len(items), ri=index("y"), qi=index("q"))
    for k in items[0].labels:
        values = np.concatenate([ex.labels[k] for ex in items])
        setattr(target, k, torch.as_tensor(values, device=device))
    return graph, target


def average_precision(y, scores):
    """Uninterpolated AP at distinct score thresholds, including ties together."""
    order = np.argsort(-scores, kind="stable")
    positives = np.cumsum(y[order], dtype=np.float64)
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(y) - 1]
    if not positives[-1] or not np.isfinite(scores).all():
        raise ValueError("Average precision needs positives and finite scores")
    gain = np.diff(np.r_[0, positives[ends]])
    return float(gain @ (positives[ends] / (ends + 1)) / positives[-1])


@torch.inference_mode()
def validate(net, validation, stats, device, size):
    net.eval()
    groups = {}
    for i in range(0, len(validation), size):
        block = validation[i : i + size]
        graph = pack([ex.graph for ex in block], device, stats)
        y = net(graph)[0].cpu().numpy()
        offset = 0
        for ex in block:
            n = len(ex.sequence)
            keep = ex.labels["known"].astype(bool)
            ap = average_precision(ex.labels["y"][keep], y[offset : offset + n][keep])
            groups.setdefault(ex.group, []).append(ap)
            offset += n
    return float(np.mean([np.mean(v) for v in groups.values()]))


def fit(train, validation, cfg, stats, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Voidseek(static=uses_static_return(cfg.model), sender=cfg.sender).to(cfg.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.02)
    steps = cfg.epochs * math.ceil(len(train) / cfg.batch_size)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00008)
    history = []
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        order = rng.permutation(len(train))
        total = torch.zeros((), device=cfg.device)
        for i in range(0, len(train), cfg.batch_size):
            items = [train[j] for j in order[i : i + cfg.batch_size]]
            graph, target = batch(items, stats, cfg.device)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(target, net(graph), contact_only=cfg.contact_only)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
            optimizer.step()
            decay.step()
            total += loss.detach() * len(items)
        row = dict(
            seed=seed,
            epoch=epoch,
            train_loss=float(total) / len(train),
            validation_ap=validate(net, validation, stats, cfg.device, cfg.batch_size),
        )
        print(json.dumps(row), flush=True)
        history.append(row)
    return net, history


def run(cfg):
    if cfg.sender != "full" and cfg.model != "updated":
        raise ValueError("Sender controls require --model updated")
    if cfg.epochs < 1 or cfg.batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")
    if cfg.out.exists():
        raise FileExistsError("Choose a new output directory")
    if cfg.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.set_float32_matmul_precision("high")
    train, validation = load_splits(cfg.manifest, cfg.model, cfg.contact_only)
    stats = training_stats(train, cfg.device)
    cfg.out.mkdir(parents=True, exist_ok=False)
    seeds = [117, 323, 733, 1559]
    weights = {k: v.cpu().numpy() for k, v in stats.items()}
    history = []
    for i, seed in enumerate(seeds):
        net, records = fit(train, validation, cfg, stats, seed)
        history.extend(records)
        weights.update(
            {
                f"{i}_{k}": v.detach().cpu().numpy()
                for k, v in net.state_dict().items()
                if not cfg.contact_only or not k.startswith("vote.")
            }
        )
    # Do not export a random coordinate head or use a deployment filename
    # for a model that has no center supervision.
    suffix = ".contacts.npz" if cfg.contact_only else ".npz"
    variant = cfg.model if cfg.sender == "full" else f"{cfg.model}.{cfg.sender}"
    model = cfg.out / (variant + suffix)
    np.savez_compressed(model, **weights)
    report = dict(
        manifest_sha256=hashlib.sha256(cfg.manifest.read_bytes()).hexdigest(),
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        train=len(train),
        validation=len(validation),
        seeds=seeds,
        torch=str(torch.__version__),
        device=cfg.device,
        batch_size=cfg.batch_size,
        model=cfg.model,
        contact_only=cfg.contact_only,
        sender=cfg.sender,
        epochs=cfg.epochs,
        history=history,
    )
    (cfg.out / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=tuple(PLACEMENTS), default="updated")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--contact-only",
        action="store_true",
        help="Train only the residue objective and save research weights without a site head.",
    )
    parser.add_argument(
        "--sender",
        choices=("full", "edge", "packing", "initial"),
        default="full",
        help="Incoming state control for updated cavity tokens.",
    )
    run(parser.parse_args())
