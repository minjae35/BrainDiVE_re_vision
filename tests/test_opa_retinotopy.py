import unittest

import laion_fmri
import numpy as np
import pandas as pd

from laion_pipeline.masks import MASK_SOURCE, higher_visual_mask
from laion_pipeline.opa_retinotopy import ENDPOINTS, PROJECT, describe, matched, summarize


class OPARetinotopy(unittest.TestCase):
    results = PROJECT / "references/opa_retinotopy/results"

    def test_circular_summary_wraps(self):
        theta = np.deg2rad([359., 1.])
        data = pd.DataFrame(dict(valid=True, fit=True, passes_filter=True, lower=-np.sin(theta),
                                 horiz=np.cos(theta), contra=np.cos(theta), winner="standard",
                                 **{k: [1., 2.] for k in ("ecc", "sd", "r2", "r2cv", "half_cv", "nc", "x", "y", "z")}))
        row = describe(data)
        self.assertAlmostEqual(min(row["angle_deg"], 360-row["angle_deg"]), 0.)
        self.assertGreater(row["resultant"], .99)

    def test_matching_without_replacement_and_with_calipers(self):
        a = pd.DataFrame(dict(x=[0., 1., 20., 30.], y=0., z=0., winner="standard", r2cv=.5))
        b = a.assign(x=[0., 2., 21., 50.], winner=["corners", "standard", "standard", "standard"],
                     r2cv=[.5, .5, .7, .5])
        ma, mb, distance = matched(a, b, False)
        self.assertEqual(len(distance), 3)
        self.assertTrue(ma.index.is_unique and mb.index.is_unique)
        ma, mb, distance = matched(a, b, True)
        self.assertEqual(list(zip(ma.index, mb.index)), [(1, 1)])
        self.assertEqual(distance[0], 1.)

    def test_saved_denominators_and_official_loader(self):
        saved = pd.read_csv(self.results/"hemispheres.csv")
        self.assertEqual(len(saved), 20)
        np.testing.assert_array_equal(saved.n, saved[["no_fit", "filtered_out", "incomplete", "valid"]].sum(axis=1))
        np.testing.assert_array_equal(saved.valid, saved[["standard","corners","foveal"]].sum(axis=1))
        masks = pd.read_csv(PROJECT/"references/opa_methods/results/masks.csv.gz")
        for s in saved.subject.unique():
            sub = laion_fmri.load_subject(s)
            sd = sub.get_prf("sd", desc="filtered", mask=higher_visual_mask(sub), mask_source=MASK_SOURCE)
            for cell in saved[saved.subject.eq(s)].itertuples():
                inds = masks[masks.subject.eq(s) & masks.replication.eq(cell.cluster=="posterior")
                             & ((masks.x < 0) == (cell.hemi=="L"))].column
                self.assertEqual(cell.n, len(inds))
                valid = np.isfinite(sd[inds]) & (sd[inds] > 0)
                self.assertEqual(cell.valid, valid.sum())
                self.assertAlmostEqual(cell.sd, np.median(sd[inds][valid]), places=6)

    def test_incomplete_hemisphere_has_no_population_result(self):
        contrasts = pd.read_csv(self.results/"comparisons.csv")
        contrasts.loc[contrasts.subject.eq("sub-01") & contrasts.hemi.eq("R"), "ecc"] = np.nan
        participants, group = summarize(contrasts)
        self.assertTrue(participants.loc[participants.subject.eq("sub-01"), "ecc"].isna().all())
        observed = group[group.method.eq("observed")].set_index("metric")
        self.assertEqual(set(observed.index), set(ENDPOINTS))
        self.assertEqual(observed.loc["ecc", "n_subjects"], 4)
        self.assertTrue(np.isnan(observed.loc["ecc", "p_holm"]))
