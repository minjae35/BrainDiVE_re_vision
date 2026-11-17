import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path("/workspace/BrainDiVE_re_vision")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from laion_pipeline.ffa_union_guide import bootstrap_mean_ci, encoder_columns, thresholded_targets


class UnionGuide(unittest.TestCase):
    def test_columns_follow_the_higher_visual_order(self):
        higher = np.array([1, 0, 1, 1, 0], dtype=bool)
        roi = np.array([1, 1, 0, 1, 0], dtype=bool)
        columns = encoder_columns(higher, roi)
        self.assertTrue(np.array_equal(columns, np.array([0, 2])))

    def test_bootstrap_interval_contains_the_mean(self):
        stats = bootstrap_mean_ci([0.0, 1.0, 2.0], n_boot=2000, seed=1)
        self.assertLess(stats["bootstrap_ci95"][0], stats["mean"])
        self.assertGreater(stats["bootstrap_ci95"][1], stats["mean"])

    def test_sub01_targets_match_the_z2_counts(self):
        import laion_fmri

        subject = laion_fmri.load_subject("sub-01")
        targets = thresholded_targets(subject)
        self.assertEqual(targets["FFA"]["n"], 293)
        self.assertEqual(targets["OFA"]["n"], 129)
        self.assertIn("not the same", targets["threshold_note"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
