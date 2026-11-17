import sys
import unittest
from pathlib import Path

PROJECT = Path("/workspace/BrainDiVE_re_vision")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from laion_pipeline.guidance_n25 import (
    paired_deltas,
    standardized_selectivity,
    summarize_values,
)
from laion_pipeline.guidance_rois import SCORE_ROIS


def _response(value):
    return {roi: value for roi in SCORE_ROIS}


class GuidanceN25(unittest.TestCase):
    def test_confidence_interval_shrinks_with_more_observations(self):
        wide = summarize_values([0.0, 2.0])
        narrow = summarize_values([0.0, 2.0, 0.0, 2.0, 0.0, 2.0])
        self.assertLess(narrow["ci95"][1] - narrow["ci95"][0], wide["ci95"][1] - wide["ci95"][0])
        self.assertLess(wide["ci95"][0], wide["mean"])
        self.assertGreater(wide["ci95"][1], wide["mean"])

    def test_selectivity_uses_each_roi_reference_scale(self):
        rows = []
        for seed in range(5):
            base = {"seed": seed, "guidance_roi": "baseline", "roi_response": _response(0.0)}
            rows.append(base)
            for target in ("FFA1", "OFA", "PPA", "EBA"):
                response = _response(0.0)
                response[target] = 1.0 if target != "PPA" else 2.0
                rows.append({"seed": seed, "guidance_roi": target, "roi_response": response})
        deltas = paired_deltas(rows)
        scale = {roi: 1.0 for roi in SCORE_ROIS}
        scale["PPA"] = 2.0
        table = standardized_selectivity(deltas, scale)
        self.assertAlmostEqual(table["FFA1"]["z_delta"]["FFA1"]["mean"], 1.0)
        self.assertAlmostEqual(table["PPA"]["z_delta"]["PPA"]["mean"], 1.0)
        self.assertGreater(table["FFA1"]["selectivity_index"]["mean"], 0.0)
        self.assertGreater(table["PPA"]["selectivity_index"]["mean"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
