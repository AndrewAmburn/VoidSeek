"""Small deterministic numerical tests of the optional trainable network.

The fixture labels are synthetic and serve only to exercise data plumbing.
They do not describe the function of the example protein.
"""

import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import voidseek

ROOT = Path(__file__).resolve().parents[1]
RAW = (ROOT / "examples" / "Q7WY78.pdb").read_text()
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    import train
    from network import Voidseek, objective
    from accelerated import pack


def fixture(directory):
    rows = []
    for i, split in enumerate(("train", "train", "validation")):
        # Vary the toy length to catch incorrect offsets across batch boundaries.
        n = 42 + i * 8
        raw = (
            "\n".join(
                line
                for line in RAW.splitlines()
                if line.startswith("ATOM  ") and int(line[22:26]) <= n
            )
            + "\n"
        )
        graph, seq = voidseek.featurize(raw)
        path = directory / f"sample{i}.pdb"
        path.write_text(raw)
        labels = directory / f"labels{i}.npz"
        np.savez(
            labels,
            sequence=seq,
            contact=np.arange(n) < 6,
            known=np.arange(n) != 7,
            centers=graph.q[:1],
            ligand_atoms=graph.q[:2],
        )
        rows.append(
            dict(
                id=f"test{i}",
                group=str(i),
                split=split,
                source="predicted",
                pdb=path.name,
                labels=labels.name,
            )
        )
    manifest = directory / "examples.csv"
    with manifest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return manifest


@unittest.skipUnless(HAS_TORCH, "requires PyTorch")
class Training(unittest.TestCase):
    def test_legacy_model_import(self):
        from network import VoidSeek

        self.assertIs(VoidSeek, Voidseek)

    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest = fixture(self.root)
        self.examples, self.val = train.load_splits(self.manifest, "updated")
        self.stats = train.training_stats(self.examples, "cpu")

    def test_ap_thresholds(self):
        # A tied positive and negative enter at the highest threshold.
        scores = np.array([2.0, 2.0, 1.0])
        y = np.array([0, 1, 1])
        self.assertAlmostEqual(train.average_precision(y, scores), 7 / 12)
        self.assertAlmostEqual(train.average_precision(y[::-1], scores[::-1]), 7 / 12)

    def test_group_overlap_and_sequence_mismatch(self):
        with self.manifest.open(newline="") as f:
            rows = list(csv.DictReader(f))
        rows[-1]["group"] = rows[0]["group"]
        with self.manifest.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "group crosses"):
            train.load_splits(self.manifest, "updated")
        rows[0]["labels"] = rows[-1]["labels"]
        with self.assertRaisesRegex(ValueError, "label sequence"):
            train.load_example(rows[0], self.root, "updated")

    def test_loaded_network_matches_each_reference(self):
        for mode in voidseek.PLACEMENTS:
            predictor = voidseek.Predictor(mode)
            graph, _ = voidseek.featurize(RAW, mode)
            state = Voidseek(static=voidseek.uses_static_return(mode)).eval()
            self.assertEqual(sum(p.numel() for p in state.parameters()), 76345)
            stats = {k: torch.as_tensor(v) for k, v in predictor.stats.items()}
            packed = pack([graph], "cpu", stats)
            out = []
            for weights in predictor.nets:
                state.load_state_dict({k: torch.as_tensor(v) for k, v in weights.items()})
                with torch.no_grad():
                    y, logits, v = state(packed)
                    out.append((y.numpy(), torch.cat([logits, v], 1).numpy()))
            y, h = map(lambda seq: np.mean(seq, axis=0), zip(*out))
            reference, centers = predictor.predict_graph(graph)
            np.testing.assert_allclose(y, reference, atol=1e-4, rtol=0)
            np.testing.assert_allclose(voidseek.select(graph.q, h), centers, atol=1e-4, rtol=0)

    def test_loss_mask_scale_and_gradient(self):
        net = Voidseek().eval()
        items = self.examples
        g, t = train.batch(items, self.stats, "cpu")
        out = net(g)
        loss = objective(t, out)
        separate = []
        for ex in items:
            single, labels = train.batch([ex], self.stats, "cpu")
            separate.append(objective(labels, net(single)))
        torch.testing.assert_close(loss, torch.stack(separate).mean())
        torch.testing.assert_close(loss, objective(t, (out[0] + 100 * (1 - t.known), *out[1:])))
        loss.backward()
        self.assertTrue(
            all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        )
        t.true = t.q + 100
        self.assertTrue(torch.isfinite(objective(t, out)))

    def test_fit_reload_new_directory(self):
        cfg = SimpleNamespace(
            manifest=self.manifest,
            model="updated",
            batch_size=2,
            epochs=1,
            device="cpu",
            out=self.root / "trained",
            sender="full",
            contact_only=False,
        )
        train.run(cfg)
        private = voidseek.Predictor(weights_dir=cfg.out)
        raw = (self.root / "sample2.pdb").read_text()
        seq, logits, _, _ = private.predict(raw)
        self.assertEqual(seq, self.val[0].sequence)
        self.assertTrue(np.isfinite(logits).all())
        with self.assertRaises(FileExistsError):
            train.run(cfg)

    def test_contacts_without_coordinate_labels(self):
        for f in self.root.glob("labels*.npz"):
            with np.load(f) as z:
                data = {k: z[k] for k in ("sequence", "contact", "known")}
            np.savez(f, **data)
        cfg = SimpleNamespace(
            manifest=self.manifest,
            model="updated",
            batch_size=2,
            epochs=1,
            device="cpu",
            out=self.root / "contacts",
            sender="full",
            contact_only=True,
        )
        examples, _ = train.load_splits(self.manifest, "updated", True)
        graph, t = train.batch(examples, self.stats, "cpu")
        net = Voidseek()
        loss = objective(t, net(graph), contact_only=True)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in net.vote.parameters()))
        self.assertTrue(all(p.grad is not None for p in net.contact.parameters()))
        train.run(cfg)
        self.assertFalse((cfg.out / "updated.npz").exists())
        with np.load(cfg.out / "updated.contacts.npz") as data:
            self.assertTrue(any("contact." in k for k in data.files))
            self.assertFalse(any("vote." in k for k in data.files))

    def test_sender_controls_keep_input_and_direct_branch(self):
        graph, labels = train.batch(self.examples, self.stats, "cpu")
        feature_copy = graph.C.clone()
        direct = []
        scores = []
        for route in ("edge", "packing", "initial", "full"):
            torch.manual_seed(47)
            net = Voidseek(sender=route).eval()
            hook = net.outward.register_forward_pre_hook(
                lambda module, x: direct.append(x[0].detach().clone())
            )
            output = net(graph)
            hook.remove()
            loss = objective(labels, output, contact_only=True)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is not None for p in net.inward.parameters()))
            torch.testing.assert_close(feature_copy, graph.C)
            scores.append(output[0].detach())
        self.assertEqual(len(direct), 4)
        for h in direct[1:]:
            torch.testing.assert_close(direct[0], h)
        for y in scores[:-1]:
            self.assertFalse(torch.equal(y, scores[-1]))
        with self.assertRaises(ValueError):
            Voidseek(sender="unknown")

    def test_alternative_sender_has_no_deployment_filename(self):
        cfg = SimpleNamespace(
            manifest=self.manifest,
            model="updated",
            batch_size=2,
            epochs=1,
            device="cpu",
            out=self.root / "edges",
            sender="edge",
            contact_only=False,
        )
        train.run(cfg)
        self.assertTrue((cfg.out / "updated.edge.npz").exists())
        self.assertFalse((cfg.out / "updated.npz").exists())
        cfg.model = "static"
        with self.assertRaises(ValueError):
            train.run(cfg)
