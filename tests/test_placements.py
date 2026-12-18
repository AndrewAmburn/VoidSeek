"""Check the placement rules separately from the trained classifiers."""

import unittest
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import voidseek

RAW = (Path(__file__).resolve().parents[1] / "examples" / "Q7WY78.pdb").read_text()


class LocationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graphs = {
            k: voidseek.featurize(RAW, k, inspect_wall=True)[0]
            for k in ["updated", "probe-updated", "anchor-updated", "alpha-updated"]
        }

    def test_static_geometry_shared(self):
        for mode, original in self.graphs.items():
            self.assertEqual(len(original.q), 137)
            static, _ = voidseek.featurize(RAW, mode.replace("updated", "static"))
            for feature in ["q", "z", "I", "j", "side"]:
                np.testing.assert_array_equal(
                    getattr(original, feature), getattr(static, feature)
                )
            for name in [mode, mode.replace("updated", "static")]:
                scores, centers = voidseek.Predictor(name).predict_graph(original)
                self.assertEqual(len(scores), 322)
                self.assertTrue(np.isfinite(scores).all())
                self.assertTrue(np.isfinite(centers).all())

    def test_exclusion_radii(self):
        graph = self.graphs["probe-updated"]
        radius = {"C": 1.70, "O": 1.52, "N": 1.55, "S": 1.80}
        r = np.array([radius[e] + 1.40 for e in graph.elements])
        gaps = []
        for value in np.unique(r):
            tree = cKDTree(graph.atom_xyz[r == value])
            gaps.append(tree.query(graph.q)[0] - value)
        np.testing.assert_allclose(np.min(gaps, axis=0), 0, atol=1e-5)

    def test_wall_and_alpha_positions(self):
        graph = self.graphs["anchor-updated"]
        self.assertEqual(len(np.unique(graph.q, axis=0)), len(graph.q))
        tree = cKDTree(graph.atom_xyz)
        np.testing.assert_allclose(tree.query(graph.q)[0], 0)
        seed = self.graphs["updated"].q[0]
        np.testing.assert_allclose(graph.q[0], graph.atom_xyz[tree.query(seed)[1]])
        alpha = self.graphs["alpha-updated"]
        np.testing.assert_array_equal(
            alpha.q, alpha.x[np.linspace(0, 321, 137).round().astype(int)]
        )
        with self.assertRaisesRegex(ValueError, "different token placements"):
            voidseek.Predictor("alpha-updated").predict_graph(graph)
