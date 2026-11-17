import sys
import unittest
from pathlib import Path

import torch

PROJECT = Path("/workspace/BrainDiVE_re_vision")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from laion_pipeline.guidance_rois import (
    CLIP_GROUPS,
    baseline_is_reusable,
    grouped_softmax,
    selectivity_table,
)


def _row(seed, guidance, target_value):
    response = {roi: 0.1 for roi in (
        "FFA1", "FFA2", "OFA", "PPA", "OPA", "EBA", "FBA", "VWFA1", "VWFA2",
    )}
    if guidance != "baseline":
        response[guidance] = target_value
    return {"seed": seed, "guidance_roi": guidance, "roi_response": response}


class GuidanceRois(unittest.TestCase):
    def test_clip_groups_sum_to_one(self):
        logits = torch.tensor([3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        scores = grouped_softmax(logits, CLIP_GROUPS)
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=5)
        self.assertGreater(scores["face"], scores["place"])

    def test_baseline_reuse_requires_the_same_noise(self):
        record = {"runs": [{
            "clip_guidance_scale": 0.0,
            "steps": 50,
            "sag_scale": 0.75,
            "cfg_scale": 0.0,
            "prompt": "",
            "passed": True,
            "latent_sha256": "abc",
        }]}
        self.assertTrue(baseline_is_reusable(record, "abc"))
        self.assertFalse(baseline_is_reusable(record, "other"))

    def test_target_increase_can_be_separated_from_other_rois(self):
        rows = []
        for seed in range(5):
            rows.append(_row(seed, "baseline", 0.1))
            for roi, value in (("FFA1", 0.8), ("OFA", 0.7), ("PPA", 0.6), ("EBA", 0.5)):
                rows.append(_row(seed, roi, value))
        table = selectivity_table(rows)
        self.assertEqual(table["PPA"]["seeds_target_increased"], 5)
        self.assertEqual(table["PPA"]["seeds_target_largest_increase"], 5)
        self.assertAlmostEqual(table["PPA"]["mean_delta_from_baseline"]["PPA"]["mean"], 0.5)
        self.assertAlmostEqual(table["PPA"]["off_target_delta"]["mean"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
