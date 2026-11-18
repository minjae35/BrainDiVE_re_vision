"""Official re:vision splits. No encoder training."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

PROJECT = Path("/workspace/BrainDiVE_re_vision")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import laion_fmri
import numpy as np
from laion_fmri.splits import get_train_test_ids, list_splits
from laion_pipeline.generalize import generalization_cache, generalization_dir, run
from laion_pipeline.preprocess import ReplicationArrays, official_image_sets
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

    def test_official_splits_keep_repeats_on_one_side(self):
        for name in list_splits("sub-01"):
            train, test = official_image_sets(name, "sub-01")
            self.assertTrue(train.isdisjoint(test))
            self.assertTrue(train | test <= self.shown)
            self.assertEqual(len(train | test), 6204 if name == "ood" else 5833)

    def test_paths_stay_out_of_the_replication_run(self):
        for name in list_splits("sub-01"):
            self.assertNotEqual(generalization_cache("sub-01", name), cache_path("sub-01"))
            self.assertEqual(generalization_dir("sub-01", name), RUNS / "sub-01" / "generalization" / name)

    def test_cache_is_published_only_once(self):
        beta = np.ones((1, 2), dtype=np.float32)
        reps = np.array([1])
        arrays = ReplicationArrays("sub-01", ("ses-01",), np.array(["a"]), beta, reps,
                                   np.array(["b"]), beta, reps, 2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fold.npz"
            arrays.save_new(path)
            arrays.train_image = np.array(["c"])
            with self.assertRaises(FileExistsError):
                arrays.save_new(path)
            self.assertEqual(ReplicationArrays.load(path).train_image.tolist(), ["a"])

    def test_existing_run_is_preserved(self):
        with TemporaryDirectory() as tmp, patch("laion_pipeline.generalize.RUNS", Path(tmp)), \
                patch("torch.cuda.is_available", return_value=True):
            root = generalization_dir("sub-01", "cluster_k5_3")
            root.mkdir(parents=True)
            log = root / "train.log"
            log.write_text("partial run")
            with self.assertRaises(FileExistsError):
                run("sub-01", "cluster_k5_3", 100)
            self.assertEqual(log.read_text(), "partial run")
            self.assertEqual(list(root.iterdir()), [log])


if __name__ == "__main__":
    unittest.main(verbosity=2)
