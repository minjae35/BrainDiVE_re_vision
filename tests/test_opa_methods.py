import unittest

import numpy as np
import pandas as pd

from braindive_site import path as site_path
STUDY = site_path("study")
from laion_pipeline.generalize import generalization_cache
from laion_pipeline.opa_methods import PROJECT, agreement, summarize


class FoldLocalOPA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = PROJECT / "references/opa_methods/results"
        cls.folds = pd.read_csv(cls.out / "folds.csv")

    def test_oriented_dice_and_label_invariant_rand(self):
        a = np.array([True,True,False,False])
        self.assertEqual(agreement(a,~a),dict(ari=1.,dice_post=0.,dice_ant=0.))
        self.assertAlmostEqual(agreement(a,np.array([True,False,True,False]))["ari"],-.5)

    def test_no_available_case_cluster_mean(self):
        people, group = summarize(self.folds)
        cluster = people.query("family == 'cluster_k5' and scope == 'all'")
        np.testing.assert_array_equal(cluster.eligible_folds,4)
        self.assertTrue(cluster.h3.isna().all())
        self.assertTrue(np.isnan(group.query("family == 'cluster_k5'").delta).all())
        tau = group.query("family == 'tau' and scope == 'all'").iloc[0]
        self.assertEqual(tau.p_exact,2/32)
        self.assertEqual(tau.p_holm,5*2/32)

    def test_counts_independence_and_measured_contrast(self):
        images = pd.read_csv(self.out / "test_index.csv.gz")
        self.assertFalse(images.duplicated(["subject","split","image_name"]).any())
        for subject, rows in images.groupby("subject"):
            regular = set(rows.loc[rows.split.str.startswith("random_"), "image_name"])
            self.assertEqual(len(regular), 5833, subject)
            for prefix in ("random_", "cluster_k5_"):
                grid = rows[rows.split.str.startswith(prefix)]
                self.assertEqual(grid.split.nunique(), 5)
                self.assertFalse(grid.image_name.duplicated().any())
                self.assertEqual(set(grid.image_name), regular)
            self.assertTrue(regular.isdisjoint(rows.loc[rows.split.eq("ood"), "image_name"]))
            pairs = rows[["image_name", "stim_idx"]].drop_duplicates()
            self.assertTrue(pairs.image_name.is_unique and pairs.stim_idx.is_unique)
        for scope, table in (("all",images[images.split.ne("ood")]),("shared",images[images.shared])):
            counts = table.groupby(["subject","split","cue"]).size().unstack(fill_value=0)
            saved = self.folds[self.folds.scope.eq(scope)].set_index(["subject","split"])
            for cue in ("indoor","nature"):
                np.testing.assert_array_equal(counts[cue].sort_index(),saved[cue].sort_index())
        ix = pd.read_csv(self.out/"masks.csv.gz").query("subject == 'sub-01'")
        for split in ("tau","cluster_k5_2"):
            sample = images.query("subject == 'sub-01' and split == @split").set_index("image_name")
            with np.load(STUDY / "cache" / generalization_cache("sub-01",split).name) as cache:
                self.assertFalse(set(sample.index)&set(cache["train_image"]))
                beta = cache["test_beta"]
                roi = ix[split]
                gap = (beta[:,ix.column[roi]].mean(1,dtype=float)
                       - beta[:,ix.column[~roi]].mean(1,dtype=float))
                by_cue = pd.Series(gap,index=cache["test_image"]).groupby(sample.cue).mean()
            val = self.folds.query("subject == 'sub-01' and split == @split and scope == 'all'").iloc[0]
            self.assertAlmostEqual(by_cue.indoor-by_cue.nature,val.h3)
