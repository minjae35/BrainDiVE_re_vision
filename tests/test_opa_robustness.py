import unittest

import numpy as np
import pandas as pd

from laion_pipeline.opa_robustness import audit_tests, closed_holm, delta, groups


class FrozenOPA(unittest.TestCase):
    def test_exclusive_mention_threshold(self):
        frame = pd.DataFrame({"I": [1,2,0,2], "N": [0,1,2,2]})
        a,b = groups(frame,2)
        np.testing.assert_array_equal(a,[False,True,False,False])
        np.testing.assert_array_equal(b,[False,False,True,False])
        y = np.array([[4,0],[2,6],[0,3],[1,1]])
        np.testing.assert_array_equal(delta(y,a,b),[2,3])

    def test_closed_bonferroni_family(self):
        np.testing.assert_allclose(closed_holm(np.array([1,.0625,1])),[1,.1875,1])
        np.testing.assert_allclose(closed_holm(np.array([.025,.01,.6])),[.05,.03,.6])
        audit_tests()

    def test_image_deletions_preserve_shared_rows_and_participant_units(self):
        from laion_pipeline.opa_robustness import AUDIT, SUBJECTS
        folder = AUDIT.parents[1] / "opa_robustness/results"
        table = pd.read_csv(folder / "image_index.csv").query("dataset == 'OOD'").set_index("image_name")
        y = table[list(SUBJECTS)]
        a,b = groups(table,2)
        self.assertEqual((a.sum(), b.sum()), (11,12))
        deleted = pd.read_csv(folder / "leave_one.csv")
        images = deleted.query("unit == 'image'").set_index("omitted")
        self.assertEqual(set(images.index),set(table.index[a | b]))
        for name, row in images.iterrows():
            keep = table.index != name
            expected = y[a & keep].mean() - y[b & keep].mean()
            np.testing.assert_allclose(row[list(SUBJECTS)].astype(float),expected)
            self.assertAlmostEqual(row["mean"],expected.mean())
        means = y[a].mean()-y[b].mean()
        for row in deleted.query("unit == 'subject'").itertuples():
            self.assertAlmostEqual(row.mean,means.drop(row.omitted).mean())
