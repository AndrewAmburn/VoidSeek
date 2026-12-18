"""Tests use an archived example and exercise the release as a user would."""

import csv
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import urlopen, Request
from urllib.error import HTTPError
import importlib.util
import numpy as np
import voidseek
import batch
import viewer

ROOT = Path(__file__).resolve().parents[1]
PDB = ROOT / "examples" / "Q7WY78.pdb"
RAW = PDB.read_text()
ATOMS = [line for line in RAW.splitlines() if line.startswith("ATOM  ")]


class Reference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = voidseek.Predictor()
        cls.result = cls.net.predict(RAW)

    def test_archived_logits_positions_and_centers(self):
        seq, y, c, q = self.result
        folder = ROOT / "examples" / "expected"
        self.assertEqual((len(seq), len(c), len(q)), (322, 3, 137))
        with (folder / "residues.csv").open() as f:
            rows = list(csv.DictReader(f))
        ids = np.argsort(-y, kind="stable")
        np.testing.assert_array_equal(ids + 1, [int(r["residue"]) for r in rows])
        self.assertEqual([seq[i] for i in ids], [r["aa"] for r in rows])
        np.testing.assert_allclose(
            y[ids], [float(r["contact_logit"]) for r in rows], rtol=0, atol=1e-4
        )
        for pred, name in [(q, "positions"), (c, "centers")]:
            expected = np.loadtxt(folder / (name + ".csv"), delimiter=",", skiprows=1)
            np.testing.assert_allclose(pred, expected, rtol=0, atol=1e-4)

    def test_single_chain_only(self):
        for bad in [
            "",
            "ATOM  1",
            "MODEL 1\n" + RAW + "\nMODEL 2",
            RAW + "\n" + ATOMS[0] + "\n",
            RAW.replace(ATOMS[0], ATOMS[0][:21] + "B" + ATOMS[0][22:]),
            "\n".join(l for l in ATOMS if l[12:16].strip() == "CA"),
            "\n".join(l for l in ATOMS if int(l[22:26]) != 5),
            RAW.replace(ATOMS[0], ATOMS[0][:26] + "A" + ATOMS[0][27:]),
        ]:
            with self.assertRaises(ValueError):
                self.net.predict(bad)

    def test_experimental_confidence_and_ligand_exclusion(self):
        ref = self.net.predict(RAW, experimental=True)
        constant = "\n".join(l[:60] + " 90.00" + l[66:] for l in ATOMS)
        other = self.net.predict(constant + "\nHETATM  IGNORE")
        np.testing.assert_allclose(ref[1], other[1])
        self.assertGreater(np.max(abs(ref[1] - self.result[1])), 0.001)

    def test_static_same_positions_different_scores(self):
        static = voidseek.Predictor("static").predict(RAW)
        np.testing.assert_array_equal(static[3], self.result[3])
        self.assertGreater(np.max(abs(static[1] - self.result[1])), 0.01)

    def test_multiprocess_order(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "other.pdb"
            p.write_text("\n".join(l for l in ATOMS if int(l[22:26]) <= 160))
            data = list(batch.predict_many([PDB, p], workers=2))
            self.assertEqual([len(row[1][0]) for row in data], [322, 160])
            np.testing.assert_allclose(data[0][1][1], self.result[1], atol=0.0001)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_packed_backend(self):
        import torch

        torch.set_num_threads(1)
        from accelerated import TorchEnsemble

        short = "\n".join(l for l in ATOMS if int(l[22:26]) <= 160)
        for mode in ("updated", "static", "outward"):
            batch_items = [voidseek.featurize(r, mode) for r in (short, RAW)]
            ref = voidseek.Predictor(mode).predict(RAW)
            for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
                net = TorchEnsemble(mode, device)
                for block, pos in [(batch_items, 1), (batch_items[::-1], 0)]:
                    value = net.forward(block)[pos]
                    for i in [1, 2, 3]:
                        np.testing.assert_allclose(value[i], ref[i], rtol=0, atol=0.0001)


class Interface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = viewer.create_server(0)
        cls.root = "http://127.0.0.1:" + str(cls.srv.server_port)
        cls.t = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.t.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.t.join()

    def post(self, route, body, **extra):
        headers = {"X-Voidseek": "local", "Content-Type": "text/plain", **extra}
        req = Request(self.root + route, data=body, headers=headers)
        with urlopen(req, timeout=20) as res:
            return json.load(res)

    def test_upload_matches_demo(self):
        result = self.post("/predict", RAW.encode())
        self.assertEqual(result, self.post("/demo", b""))
        self.assertEqual(np.argmax(result["logits"]) + 1, 78)
        self.assertEqual(len(result["xyz"]), 322)

    def test_import_predicts_only_the_selected_chain(self):
        rows = [l for l in RAW.splitlines() if l.startswith("ATOM  ")]
        chain = "\n".join(l[:21] + "C" + f"{int(l[22:26])+40:4d}" + l[26:] for l in rows)
        payload = ("\n".join(rows) + "\n" + chain).encode()
        self.assertEqual(self.post("/import", payload), {"choices": {"A": 322, "C": 322}})
        predicted = self.post("/import", payload, **{"X-Chain": "C"})
        self.assertEqual(predicted.pop("chain"), "C")
        self.assertEqual(predicted.pop("numbers"), list(map(str, range(41, 363))))
        self.assertEqual(predicted, self.post("/demo", b""))
        with self.assertRaises(HTTPError) as exc:
            self.post("/import", payload, **{"X-Chain": "Z"})
        self.assertEqual(exc.exception.code, 422)

    def test_comparison_reuses_exact_geometry(self):
        reply = self.post("/demo", b"")
        graph, sequence = voidseek.featurize(RAW, inspect_wall=True)
        self.assertEqual(reply["sequence"], sequence)
        np.testing.assert_array_equal(reply["incoming"], graph.I)
        np.testing.assert_array_equal(reply["outgoing"], graph.j)
        self.assertFalse(hasattr(graph, "Z"))
        for mode, field in [("updated", "logits"), ("static", "static")]:
            net = voidseek.Predictor(mode)
            np.testing.assert_allclose(net.predict(RAW)[1], reply[field], atol=1e-6)
            np.testing.assert_allclose(net.predict_graph(graph)[0], reply[field], atol=1e-6)
        self.assertFalse(hasattr(graph, "Z"))
        with self.assertRaisesRegex(ValueError, "placements"):
            voidseek.Predictor("outward").predict_graph(graph)
        xyz = np.asarray(reply["atoms"]["xyz"])
        for token, neighbors in zip(reply["tokens"], reply["wall"]):
            self.assertEqual(len(set(neighbors)), 24)
            distances = np.linalg.norm(xyz - token, axis=1)
            np.testing.assert_allclose(distances[neighbors], np.sort(distances)[:24], atol=1e-5)

    def test_malformed_and_cross_origin_rejected(self):
        for text, headers, code in [
            (b"broken", {}, 422),
            (b"", {"Origin": "https://example.com"}, 403),
            (b"", {"Host": "example.com"}, 403),
        ]:
            with self.assertRaises(HTTPError) as exc:
                self.post("/predict", text, **headers)
            self.assertEqual(exc.exception.code, code)

    def test_data_paths_are_private(self):
        for path in ["/weights/updated.npz", "/../voidseek.py", "/examples/Q7WY78.pdb"]:
            with self.assertRaises(HTTPError) as exc:
                urlopen(self.root + path, timeout=5)
            self.assertEqual(exc.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
