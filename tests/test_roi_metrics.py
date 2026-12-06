import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from braindive_site import path as site_path
STUDY = site_path("study")
from unittest.mock import patch
from laion_pipeline.metrics import voxel_correlation, voxel_ols_r2, voxel_r2
from laion_pipeline.preprocess import ReplicationArrays, training_validation_split
from laion_pipeline.roi_eval import load_epoch100
from laion_pipeline.rois import encoder_indices, roi_placement


class RoiMetrics(unittest.TestCase):
    def test_pearson_r2_ignores_scale_and_ols_r2_does_not(self):
        observed = np.array([[0.0], [1.0], [2.0]], dtype=np.float64)
        scaled = observed * 2
        self.assertAlmostEqual(float(voxel_correlation(scaled, observed)[0]), 1.0)
        self.assertAlmostEqual(float(voxel_r2(scaled, observed)[0]), 1.0)
        self.assertLess(float(voxel_ols_r2(scaled, observed)[0]), 0.0)
        flipped = -observed
        self.assertAlmostEqual(float(voxel_correlation(flipped, observed)[0]), -1.0)
        self.assertAlmostEqual(float(voxel_r2(flipped, observed)[0]), 1.0)

    def test_encoder_indices_follow_the_higher_visual_axis(self):
        higher = np.array([1, 0, 1, 1, 0], dtype=bool)
        roi = np.array([1, 1, 0, 1, 0], dtype=bool)
        mapped = encoder_indices(higher, roi)
        self.assertEqual(mapped["n_roi"], 3)
        self.assertEqual(mapped["n_in_encoder"], 2)
        self.assertEqual(mapped["n_outside_encoder"], 1)
        self.assertTrue(np.array_equal(mapped["indices"], [0, 2]))
        general = np.array([1, 0, 1, 1, 1], dtype=bool)
        early = np.array([0, 0, 1, 0, 0], dtype=bool)
        placed = roi_placement(higher, general, early, roi)
        self.assertEqual(placed["n_in_evc"], 0)
        self.assertEqual(placed["n_outside_laiongeneral"], 1)

    def test_validation_split_stays_inside_training_images(self):
        arrays = ReplicationArrays.load(STUDY / "cache" / "sub-01_replication_higher.npz")
        fit_idx, val_idx = training_validation_split(arrays.train_image, fraction=0.1, seed=0)
        again_fit, again_val = training_validation_split(arrays.train_image, fraction=0.1, seed=0)
        self.assertTrue(np.array_equal(fit_idx, again_fit))
        self.assertTrue(np.array_equal(val_idx, again_val))
        self.assertEqual(len(fit_idx) + len(val_idx), 4712)
        self.assertTrue(set(fit_idx).isdisjoint(set(val_idx)))
        val_names = set(arrays.train_image[val_idx])
        self.assertTrue(val_names.isdisjoint(set(arrays.test_image)))
        self.assertEqual(len(val_idx), 471)

    def test_epoch100_checkpoint_loads_at_the_trained_width(self):
        with patch("laion_pipeline.roi_eval.CHECKPOINT", STUDY / "runs/sub-01/full100/real/00100.chkpt"):
            readout = load_epoch100(9248, torch.device("cpu"))
        weight = readout.final_1_higher.weight
        self.assertEqual(tuple(weight.shape), (9248, 512))
        self.assertFalse(weight.requires_grad)
        recorded = json.loads((STUDY / "runs" / "sub-01" / "full100" / "metrics.json").read_text())
        last = recorded["models"]["real"]["history"][-1]
        self.assertEqual(last["epoch"], 100)
        self.assertAlmostEqual(last["mean_r2"], 0.2159330360656254)
        self.assertAlmostEqual(last["median_r2"], 0.20157006755846751)
        self.assertAlmostEqual(last["train_loss"], 0.25036767102360524)


if __name__ == "__main__":
    unittest.main(verbosity=2)
