import unittest

import numpy as np
import pandas as pd

from laion_pipeline.roi_generalization import METRICS, OPA, REF, effect, inference


class ROIResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = REF / "roi"
        cls.folds = pd.read_csv(cls.out / "folds.csv")
        cls.people = pd.read_csv(cls.out / "participants.csv")
        cls.ood = pd.read_csv(cls.out / "ood_calibration.csv")

    def test_fold_means_and_archived_reference(self):
        keys = ["subject", "split"]
        full = self.folds.query("roi == 'higher'").set_index(keys)
        reference = pd.read_csv(REF / "folds.csv").set_index(keys)
        self.assertEqual(len(full), 60)
        pd.testing.assert_frame_equal(full[list(METRICS)].sort_index(),
                                      reference[list(METRICS)].sort_index(), atol=1e-6, rtol=0)
        groups = ["subject", "roi", "family"]
        by_fold = self.folds.groupby(groups)
        count = by_fold.size()
        expected = count.index.get_level_values("family").isin(["random", "cluster_k5"])
        np.testing.assert_array_equal(count, np.where(expected, 5, 1))
        pd.testing.assert_frame_equal(by_fold[list(METRICS)].mean(),
                                      self.people.set_index(groups)[list(METRICS)].sort_index())

    def test_opa_partition_on_independent_images_only(self):
        parts = self.folds[self.folds.roi.isin(OPA)]
        self.assertEqual(len(parts), 10)
        self.assertTrue(parts.family.eq("ood").all())
        self.assertTrue(parts.rep_train_in_test.eq(0).all())
        common = self.folds.query("roi == 'OPA' and family != 'ood'")
        self.assertEqual(len(common), 55)
        self.assertTrue(common.rep_train_in_test.gt(0).all())
        for subject, sub in parts.groupby("subject"):
            parent = self.folds.query("subject == @subject and split == 'ood' and roi == 'OPA'").iloc[0]
            self.assertEqual(sub.voxels.sum(), parent.voxels)
            mean = np.average(sub[list(METRICS)], axis=0, weights=sub.voxels)
            np.testing.assert_allclose(mean, parent[list(METRICS)].astype(float), atol=1e-10)

    def test_ood_calibration_and_paired_interaction(self):
        np.testing.assert_allclose(self.ood.pearson_r2 - self.ood.ols_r2,
                                   self.ood.offset_penalty + self.ood.scale_penalty, atol=1e-10)
        stats = inference(self.people, self.ood)
        w = self.people.pivot(index="subject", columns=["roi", "family"], values="pearson_r2")
        deltas = w.xs("cluster_k5", level="family", axis=1) - w.xs("random", level="family", axis=1)
        diff = deltas.FFA - deltas.OPA
        row = stats.query("test_family == 'cluster_interaction' and left == 'FFA' and right == 'OPA'"
                          " and metric == 'pearson_r2'").iloc[0]
        self.assertAlmostEqual(row.delta, diff.mean())
        self.assertEqual(row.n_negative, (diff < 0).sum())
        self.assertEqual(row.p_exact, 2 / 32)
        self.assertEqual(row.p_holm, 6 * 2 / 32)
        with self.assertRaises(ValueError):
            effect(diff.iloc[:4])
