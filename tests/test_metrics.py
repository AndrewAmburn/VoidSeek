"""Compact numerical definitions used to replay ranked outcomes."""

import unittest
from analysis.rank_metrics import ap_from_ranks


class MetricTests(unittest.TestCase):
    def test_precision_recall_steps(self):
        self.assertAlmostEqual(ap_from_ranks([1, 4, 6], [1, 4, 6], 8), (1 + 2 / 4 + 3 / 6) / 3)
        # One positive in the first tie, two more in the second.
        self.assertAlmostEqual(ap_from_ranks([1, 4, 5], [3, 6, 6], 6), (1 / 3 + 2 * 3 / 6) / 3)
        self.assertEqual(ap_from_ranks([1, 2], [2, 2], 7), 1.0)

    def test_bad_ties_and_invalid_indices(self):
        for ranks, ends in [
            ([], []),
            ([3, 2], [3, 4]),
            ([2, 3], [3, 4]),
            ([1, 4], [1, 3]),
            ([1], [8]),
        ]:
            with self.subTest(ranks=ranks, ends=ends):
                with self.assertRaises(ValueError):
                    ap_from_ranks(ranks, ends, 6)
