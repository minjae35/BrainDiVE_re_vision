import unittest

import numpy as np
import pandas as pd

from laion_pipeline.opa_threshold import REF, SUBJECTS, contrasts


class ThresholdOrder(unittest.TestCase):
    def test_measured_interaction_and_minimum_support(self):
        inside = np.arange(10) < 5
        beta = np.zeros((10, 4))
        beta[inside] = [2, 99, 4, 1]
        columns = np.array([0, 2, 3])
        post = np.array([True, True, False])
        np.testing.assert_array_equal(contrasts(beta, columns, post, inside, ~inside), [3, 1, 2])
        self.assertTrue(np.isnan(contrasts(beta, columns, post, inside & (np.arange(10) > 0), ~inside)).all())

    def test_output_grid_and_paired_changes(self):
        results = REF / "opa_threshold/results"
        cells = pd.read_csv(results / "effects.csv")
        group = pd.read_csv(results / "group.csv")
        self.assertFalse(cells.duplicated(["subject", "model", "scope"]).any())
        eligible = cells[["indoor", "nature"]].min(axis=1).ge(5)
        np.testing.assert_array_equal(cells.threshold_first.notna(), eligible)
        np.testing.assert_allclose(cells.threshold_first - cells.primary_roi, cells.change, atol=1e-12)
        primary = cells.query("model == 'primary'")
        self.assertEqual(set(primary.subject), set(SUBJECTS))
        self.assertEqual(len(primary), 5)
        self.assertAlmostEqual(primary.primary_roi.mean(), .275, places=3)
        cluster = cells[cells.model.str.startswith("cluster") & cells.scope.eq("all")]
        self.assertEqual((len(cluster), cluster.change.count()), (25, 20))
        self.assertTrue(group.query("model == 'cluster'").delta.isna().all())
