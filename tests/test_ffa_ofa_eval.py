import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path("/workspace/BrainDiVE_re_vision")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from laion_pipeline.ffa_ofa_eval import face_relative_selectivity, preference_counts
from laion_pipeline.ffa_transfer import seed_contrasts, seed_tests
from laion_pipeline.guidance_rois import SCORE_ROIS
from laion_pipeline.replication import SEEDS, SUBJECTS


def _flat(value):
    return [value, value]


class FaceRelative(unittest.TestCase):
    def test_place_drop_does_not_create_within_face_selectivity(self):
        deltas = {"FFA1": {}, "OFA": {}}
        for roi in SCORE_ROIS:
            deltas["FFA1"][roi] = _flat(0.0)
            deltas["OFA"][roi] = _flat(0.0)
        for roi in ("FFA1", "FFA2", "OFA"):
            deltas["FFA1"][roi] = _flat(1.0)
        deltas["FFA1"]["PPA"] = _flat(-4.0)
        deltas["FFA1"]["OPA"] = _flat(-4.0)
        scale = {roi: 1.0 for roi in SCORE_ROIS}
        table = face_relative_selectivity(deltas, scale)
        self.assertAlmostEqual(table["FFA1"]["within_face_index"]["mean"], 0.0)
        self.assertGreater(table["FFA1"]["all_roi_index"]["mean"], 0.5)

    def test_preference_margin_can_call_a_tie(self):
        counts = preference_counts([0.2, -0.2, 0.01], margin=0.05)
        self.assertEqual(counts, {"FFA1": 1, "OFA": 1, "Same": 1, "margin": 0.05, "n": 3})

    def test_crossed_face_scores_use_the_evaluators_reference(self):
        frame = pd.DataFrame([(g, e, s, t, 3., 2., 1., 1.) for g in SUBJECTS for e in SUBJECTS
                              if g != e for s in SEEDS for t in ("FFA", "OFA")],
                             columns=["guide", "evaluator", "seed", "target", "FFA", "OFA", "FFA_base", "OFA_base"])
        sd = {"FFA": dict(zip(SUBJECTS, range(1, 6))), "OFA": dict.fromkeys(SUBJECTS, 1.)}
        effects = seed_contrasts(frame, sd)
        for i, e in enumerate(SUBJECTS, 1):
            rows = effects[effects.evaluator == e]
            np.testing.assert_allclose(rows.ffa_selectivity_z, 2 / i - 1)
            np.testing.assert_allclose(rows.ofa_selectivity_z, 1 - 2 / i)
        with self.assertRaises(ValueError):
            seed_contrasts(frame.iloc[1:], sd)

    def test_exact_seed_sign_flips_include_ties(self):
        tests = seed_tests(pd.DataFrame({"equal": np.zeros(25), "one_sign": np.ones(25),
                                         "two_positive": [1, 1] + [0] * 23}))
        self.assertEqual(tests["equal"]["p"], 1)
        self.assertEqual(tests["one_sign"]["p"], 2 / 2**25)
        self.assertEqual(tests["two_positive"]["p"], .5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
