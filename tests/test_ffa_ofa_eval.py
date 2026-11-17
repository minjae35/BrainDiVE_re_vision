import sys
import unittest
from pathlib import Path

PROJECT = Path("/workspace/BrainDiVE_re_vision")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from laion_pipeline.ffa_ofa_eval import face_relative_selectivity, preference_counts
from laion_pipeline.guidance_rois import SCORE_ROIS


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
