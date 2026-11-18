"""Official re:vision splits. No encoder training."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT = Path("/workspace/BrainDiVE_re_vision")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import laion_fmri
from laion_fmri.splits import get_train_test_ids, list_splits
from laion_pipeline.generalize import PILOT_SPLITS, generalization_cache, generalization_dir
from laion_pipeline.preprocess import official_image_sets
from laion_pipeline.train import RUNS, cache_path


class OfficialSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.subject = laion_fmri.load_subject("sub-01")
        cls.shown = set(cls.subject.metadata["image_name"].astype(str))

    def test_sub01_pool_has_the_twelve_splits(self):
        names = list_splits("sub-01")
        self.assertEqual(
            names,
            [f"random_{i}" for i in range(5)]
            + [f"cluster_k5_{i}" for i in range(5)]
            + ["tau", "ood"],
        )

    def test_random_folds_partition_the_pool_once(self):
        tests = [set(get_train_test_ids(f"random_{i}", "sub-01")[1]) for i in range(5)]
        for left in range(5):
            for right in range(left + 1, 5):
                self.assertTrue(tests[left].isdisjoint(tests[right]))
        self.assertEqual(len(set.union(*tests)), 5833)

    def test_cluster_folds_partition_the_pool_once(self):
        tests = [set(get_train_test_ids(f"cluster_k5_{i}", "sub-01")[1]) for i in range(5)]
        for left in range(5):
            for right in range(left + 1, 5):
                self.assertTrue(tests[left].isdisjoint(tests[right]))
        self.assertEqual(len(set.union(*tests)), 5833)

    def test_pilot_splits_keep_repeats_on_one_side(self):
        for name in PILOT_SPLITS:
            train, test = official_image_sets(name, "sub-01")
            self.assertTrue(train.isdisjoint(test))
            self.assertTrue(train | test <= self.shown)
            self.assertIn(len(train), (4666,))
            self.assertEqual(len(test), 1167)
            both = self.shown & train & test
            self.assertEqual(both, set())

    def test_paths_stay_out_of_the_replication_run(self):
        for name in PILOT_SPLITS:
            self.assertNotEqual(generalization_cache("sub-01", name), cache_path("sub-01"))
            run = generalization_dir("sub-01", name)
            self.assertTrue(str(run).endswith(f"generalization/{name}"))
            self.assertFalse(str(RUNS / "sub-01" / "full100") in str(run) and str(run).endswith("full100"))
            self.assertNotEqual(run, RUNS / "sub-01" / "full100")


if __name__ == "__main__":
    unittest.main(verbosity=2)
