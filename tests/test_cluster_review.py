import unittest

import numpy as np
import pandas as pd

from braindive_site import path
from laion_pipeline.cluster_review import INPUT, KEY, ROOT, repeat_summary


class ClusterReview(unittest.TestCase):
    def test_half_effect_is_image_equal(self):
        t = pd.DataFrame(dict(cue=["indoor", "indoor", "nature"], odd=[2., 6., 2.],
                              even=[3., 7., 1.], reps=[3, 12, 4]))
        s = repeat_summary(t, True)
        self.assertEqual((s["h3_odd"], s["h3_even"], s["uneven_repeats"]), (2, 4, 1))
        self.assertNotIn("h3_even", repeat_summary(t, False))

    def test_published_grid_and_denominators(self):
        out = path("workspace") / "test-fixtures/references/final_report/results"
        a = pd.read_csv(out / "cluster.csv").set_index(KEY).sort_index()
        old = pd.read_csv(INPUT / "folds.csv").query("family == 'cluster_k5' and scope == 'all'").set_index(KEY).sort_index()
        pd.testing.assert_frame_equal(a[old.columns], old)
        mix = pd.read_csv(out / "source_mix.csv").groupby(KEY + ["cue"]).images.sum().unstack()
        pd.testing.assert_frame_equal(mix, a[mix.columns], check_names=False)
        self.assertTrue(a[["h3", "h3_odd", "h3_even"]].isna().eq(~a.eligible, axis=0).all().all())
        self.assertTrue(a.half_r.between(-1, 1).all())
        # Equal-sized repeat halves must average back to the full contrast.
        equal = a[a.eligible & a.uneven_repeats.eq(0)]
        np.testing.assert_allclose((equal.h3_odd + equal.h3_even) / 2, equal.h3, atol=2e-5)
        self.assertEqual(a.direction.value_counts().to_dict(), {"positive": 14, "negative": 6, "unavailable": 5})
