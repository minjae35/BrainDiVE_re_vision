import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path("/workspace/BrainDiVE_re_vision")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from laion_pipeline.ffa_union import (
    bonferroni_adjust,
    ffa_union_account,
    holm_adjust,
)


class FfaUnion(unittest.TestCase):
    def test_holm_stops_after_the_first_failure(self):
        adjusted = holm_adjust([0.01, 0.04, 0.03])
        self.assertLess(adjusted[0], 0.05)
        self.assertGreaterEqual(adjusted[1], 0.05)
        self.assertGreaterEqual(adjusted[2], 0.05)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in adjusted))

    def test_bonferroni_is_harsher_than_one_test(self):
        self.assertEqual(bonferroni_adjust([0.02]), [0.02])
        self.assertGreater(bonferroni_adjust([0.02, 0.02])[0], 0.02)

    def test_union_keeps_only_encoder_voxels_in_the_objective_count(self):
        higher = np.array([1, 1, 1, 0, 0], dtype=bool)
        general = np.array([1, 1, 1, 1, 0], dtype=bool)
        early = np.array([0, 0, 0, 1, 0], dtype=bool)
        ffa1 = np.array([1, 0, 0, 0, 0], dtype=bool)
        ffa2 = np.array([0, 1, 0, 0, 1], dtype=bool)
        ofa = np.array([0, 0, 1, 0, 0], dtype=bool)
        account = ffa_union_account(ffa1, ffa2, ofa, higher, general, early)
        self.assertEqual(account["overlap_ffa1_ffa2"], 0)
        self.assertEqual(account["FFA_union"]["n_roi"], 3)
        self.assertEqual(account["FFA_union"]["n_in_encoder"], 2)
        self.assertEqual(account["FFA_union"]["n_outside_laiongeneral"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
