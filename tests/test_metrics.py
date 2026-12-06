import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from laion_pipeline.metrics import summarize_r2, voxel_r2
from laion_pipeline.preprocess import ReplicationArrays
from laion_pipeline.train import SHUFFLE_SEED, learning_rate


from braindive_site import path


class Metrics(unittest.TestCase):
    def test_squared_correlation(self):
        observed = np.array([[0.0, 1.0], [1.0, 3.0], [2.0, 5.0]], dtype=np.float32)
        perfect = observed * 2 + 1
        flipped = observed * -1
        self.assertTrue(np.allclose(voxel_r2(perfect, observed), [1.0, 1.0]))
        self.assertTrue(np.allclose(voxel_r2(flipped, observed), [1.0, 1.0]))
        constant = np.zeros_like(observed)
        self.assertTrue(np.isnan(voxel_r2(constant, observed)).all())

    def test_summary_ignores_nonfinite_voxels(self):
        summary = summarize_r2(np.array([0.2, np.nan, 0.4]))
        self.assertEqual(summary["n_finite"], 2)
        self.assertAlmostEqual(summary["mean_r2"], 0.3)
        self.assertAlmostEqual(summary["median_r2"], 0.3)

    def test_decay_follows_the_hundred_epoch_horizon(self):
        self.assertAlmostEqual(learning_rate(1, 100), 3e-4 * (0.5 ** 0.01))
        self.assertAlmostEqual(learning_rate(100, 100), 3e-4 * 0.5)

    def test_cached_split_and_shuffle_permutation(self):
        arrays = ReplicationArrays.load(path("study") / "cache/sub-01_replication_higher.npz")
        self.assertEqual(arrays.train_beta.shape, (4712, 9248))
        self.assertEqual(arrays.test_beta.shape, (641, 9248))
        self.assertTrue(set(arrays.train_image).isdisjoint(set(arrays.test_image)))
        permutation = np.random.RandomState(SHUFFLE_SEED).permutation(4712)
        self.assertEqual(len(np.unique(permutation)), 4712)
        self.assertFalse(np.array_equal(permutation, np.arange(4712)))
        self.assertFalse(np.array_equal(arrays.train_beta, arrays.train_beta[permutation]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
