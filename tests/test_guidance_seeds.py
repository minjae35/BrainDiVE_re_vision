import sys
import unittest
from pathlib import Path

import torch

PROJECT = Path("/workspace/BrainDiVE_re_vision")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from laion_pipeline.guidance_seeds import condition_stats, initial_latents, latent_sha256


class GuidanceSeeds(unittest.TestCase):
    def test_one_seed_has_one_initial_noise(self):
        first = initial_latents(0, torch.float16, torch.device("cpu"))
        second = initial_latents(0, torch.float16, torch.device("cpu"))
        other = initial_latents(1, torch.float16, torch.device("cpu"))
        self.assertEqual(latent_sha256(first), latent_sha256(second))
        self.assertNotEqual(latent_sha256(first), latent_sha256(other))

    def test_condition_stats_use_sample_std(self):
        stats = condition_stats([0.0, 2.0])
        self.assertEqual(stats["n"], 2)
        self.assertAlmostEqual(stats["mean"], 1.0)
        self.assertAlmostEqual(stats["std"], 1.41421356237, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
