"""Sub-03 uses its own mask. These checks do not train or generate images."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import laion_fmri
from laion_fmri.stimuli import load_stimuli
from laion_pipeline.indexing import assert_session_index
from laion_pipeline.masks import higher_visual_mask
from laion_pipeline.preprocess import ReplicationArrays, replication_image_sets
from laion_pipeline.sub03_score import (
    direction_vs_sub01,
    paired_increases,
    standardize,
    within_face,
)
from laion_pipeline.sub03_score import checkpoint_file, score_dir
from laion_pipeline.subject_compare import across_subjects
from laion_pipeline.train import _write_metrics, cache_path


class Sub03Index(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.subject = laion_fmri.load_subject("sub-03")
        cls.stimuli = load_stimuli(cls.subject._data_dir)

    def test_thirty_sessions_align_image_trial_and_beta_volume(self):
        sessions = self.subject.get_sessions()
        self.assertEqual(len(sessions), 30)
        self.assertEqual(sessions[0], "ses-01")
        self.assertEqual(sessions[-1], "ses-30")
        for session in sessions:
            summary = assert_session_index(self.subject, session)
            self.assertGreaterEqual(summary["n_runs"], 2)
            self.assertEqual(summary["boundaries"][1]["beta_index"], 0)
            self.assertGreater(summary["boundaries"][1]["volume_index"], 0)

    def test_split_is_4712_and_641_without_overlap(self):
        train, test = replication_image_sets(self.stimuli.metadata, "sub-03")
        self.assertEqual(len(train), 4712)
        self.assertEqual(len(test), 641)
        self.assertTrue(train.isdisjoint(test))

    def test_higher_visual_mask_is_not_the_sub01_width(self):
        higher = higher_visual_mask(self.subject)
        self.assertEqual(higher.ndim, 1)
        self.assertGreater(int(higher.sum()), 0)
        self.assertNotEqual(int(higher.sum()), 9248)

    def test_cache_path_is_separate_from_sub01(self):
        paths = [cache_path(subject) for subject in ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")]
        self.assertEqual(len(set(paths)), 5)
        self.assertTrue(str(cache_path("sub-05")).endswith("sub-05_replication_higher.npz"))
        scores = [score_dir(subject) for subject in ("sub-03", "sub-05", "sub-06", "sub-07")]
        self.assertEqual(len(set(scores)), 4)
        self.assertNotEqual(checkpoint_file("sub-05"), checkpoint_file("sub-01"))

    def test_subject_means_are_not_pooled_seeds(self):
        records = [
            {"subject": "a", "ffa_increase": {"mean": 1.0, "ci95": [0.5, 1.5]}},
            {"subject": "b", "ffa_increase": {"mean": -1.0, "ci95": [-1.5, -0.5]}},
        ]
        summary = across_subjects(records, "ffa_increase")
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["mean"], 0.0)
        self.assertEqual(summary["n_seed_ci_above_0"], 1)
        self.assertEqual(summary["n_seed_ci_below_0"], 1)
        self.assertIn("one mean per subject", summary["unit"])


class Sub03Contrasts(unittest.TestCase):
    def test_paired_increase_and_standardized_within_face(self):
        scored = []
        for seed in range(2):
            scored.append({
                "seed": seed,
                "guidance_roi": "baseline",
                "roi_response": {"FFA_z": 0.0, "OFA_z": 0.0, "FFA1": 0.0, "FFA2": 0.0, "OFA": 0.0},
            })
            scored.append({
                "seed": seed,
                "guidance_roi": "FFA",
                "roi_response": {"FFA_z": 2.0, "OFA_z": 1.0, "FFA1": 0.0, "FFA2": 0.0, "OFA": 0.0},
            })
            scored.append({
                "seed": seed,
                "guidance_roi": "OFA",
                "roi_response": {"FFA_z": 0.5, "OFA_z": 1.5, "FFA1": 0.0, "FFA2": 0.0, "OFA": 0.0},
            })
        increases = paired_increases(scored)
        self.assertEqual(increases["FFA"]["FFA_z"], [2.0, 2.0])
        scaled = standardize(increases, {"FFA_z": 2.0, "OFA_z": 1.0, "FFA1": 1.0, "FFA2": 1.0, "OFA": 1.0})
        self.assertEqual(scaled["FFA"]["FFA_z"], [1.0, 1.0])
        gaps = within_face(scaled)
        self.assertEqual(gaps["FFA"], [0.0, 0.0])
        self.assertEqual(gaps["OFA"], [1.25, 1.25])

    def test_direction_requires_the_same_nonzero_sign(self):
        sub03 = {
            "paired_delta": {
                "FFA": {"FFA_z": {"mean": 0.2}},
                "OFA": {"OFA_z": {"mean": 0.1}},
            },
            "raw_within_face": {"FFA": {"mean": 0.05}, "OFA": {"mean": -0.01}},
        }
        sub01 = {
            "paired_delta": {
                "FFA": {"FFA_z": {"mean": 0.9}},
                "OFA": {"OFA_z": {"mean": 0.7}},
            },
            "within_face_ffa_minus_ofa": {"FFA": {"mean": 0.3}, "OFA": {"mean": -0.02}},
        }
        compared = direction_vs_sub01(sub03, sub01)
        self.assertTrue(all(row["same_direction"] for row in compared.values()))
        sub03["raw_within_face"]["OFA"]["mean"] = 0.01
        self.assertFalse(direction_vs_sub01(sub03, sub01)["OFA guidance prefers OFA_z"]["same_direction"])

    def test_parallel_metric_writes_keep_both_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {"subject": "sub-03"}
            _write_metrics(root, config, "real", [{"mean_r2": 0.2, "median_r2": 0.1}])
            results = _write_metrics(root, config, "shuffle", [{"mean_r2": 0.01, "median_r2": 0.0}])
            self.assertTrue(results["real_beats_shuffle"])
            saved = json.loads((root / "metrics.json").read_text())
            self.assertEqual(set(saved["models"]), {"real", "shuffle"})


class Sub03Cache(unittest.TestCase):
    def test_saved_arrays_match_the_split(self):
        from braindive_site import path as site_path
        STUDY = site_path("study")
        path = STUDY / "cache" / cache_path("sub-03").name
        self.assertTrue(path.exists(), "replication cache has not been built")
        arrays = ReplicationArrays.load(path)
        self.assertEqual(arrays.subject_id, "sub-03")
        self.assertEqual(len(arrays.sessions), 30)
        self.assertEqual(arrays.train_beta.shape[0], 4712)
        self.assertEqual(arrays.test_beta.shape[0], 641)
        self.assertEqual(arrays.train_beta.shape[1], arrays.n_higher_voxels)
        self.assertNotEqual(arrays.n_higher_voxels, 9248)
        self.assertTrue(set(arrays.train_image).isdisjoint(set(arrays.test_image)))
        self.assertTrue(np.isfinite(arrays.train_beta).all())
        self.assertTrue(np.isfinite(arrays.test_beta).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
