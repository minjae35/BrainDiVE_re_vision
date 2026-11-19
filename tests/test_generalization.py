"""Official re:vision splits. No encoder training."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch

PROJECT = Path("/workspace/BrainDiVE_re_vision")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import laion_fmri
import numpy as np
import pandas as pd
from laion_fmri.splits import get_train_test_ids, list_splits
from laion_pipeline.generalize import generalization_cache, generalization_dir, run
from laion_pipeline.generalization_analysis import contrasts, score_components
from laion_pipeline.generalization_queue import SPLITS, SUBJECTS, summarize, worker
from laion_pipeline.preprocess import ReplicationArrays, official_image_sets
from laion_pipeline.train import RUNS, cache_path


class Analysis(unittest.TestCase):
    def test_ood_gap_separates_offset_and_scale(self):
        y = np.array([[-1.], [0.], [1.]])
        result = score_components(2 * y + 3, y)
        self.assertAlmostEqual(result["pearson_r2"], 1.)
        self.assertAlmostEqual(result["offset_penalty"], 13.5)
        self.assertAlmostEqual(result["scale_penalty"], 1.)
        self.assertAlmostEqual(result["ols_r2"], -13.5)

    def test_unit_of_contrast_is_the_participant(self):
        frame = pd.DataFrame([dict(subject=s, family=k, pearson_r2=i + d, ols_r2=i + d)
                              for i, s in enumerate(SUBJECTS)
                              for k, d in (("random", 0.), ("tau", 0.), ("cluster_k5", -.25), ("ood", 0.))])
        cluster = contrasts(frame).query("family == 'cluster_k5'")
        np.testing.assert_allclose(cluster.delta, -.25)
        np.testing.assert_allclose(cluster.p_exact, 2 / 32)
        np.testing.assert_allclose(cluster.p_holm, .375)


class OfficialSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.subject = laion_fmri.load_subject("sub-01")
        cls.shown = set(cls.subject.metadata["image_name"].astype(str))

    def test_sub01_pool_has_the_twelve_splits(self):
        names = list_splits("sub-01")
        self.assertEqual(
            names,
            [f"random_{i}" for i in range(5)]
            + [f"cluster_k5_{i}" for i in range(5)]
            + ["tau", "ood"],
        )

    def test_random_folds_partition_the_pool_once(self):
        tests = [set(get_train_test_ids(f"random_{i}", "sub-01")[1]) for i in range(5)]
        for left in range(5):
            for right in range(left + 1, 5):
                self.assertTrue(tests[left].isdisjoint(tests[right]))
        self.assertEqual(len(set.union(*tests)), 5833)

    def test_cluster_folds_partition_the_pool_once(self):
        tests = [set(get_train_test_ids(f"cluster_k5_{i}", "sub-01")[1]) for i in range(5)]
        for left in range(5):
            for right in range(left + 1, 5):
                self.assertTrue(tests[left].isdisjoint(tests[right]))
        self.assertEqual(len(set.union(*tests)), 5833)

    def test_official_splits_keep_repeats_on_one_side(self):
        for name in list_splits("sub-01"):
            train, test = official_image_sets(name, "sub-01")
            self.assertTrue(train.isdisjoint(test))
            self.assertTrue(train | test <= self.shown)
            self.assertEqual(len(train | test), 6204 if name == "ood" else 5833)

    def test_paths_stay_out_of_the_replication_run(self):
        for name in list_splits("sub-01"):
            self.assertNotEqual(generalization_cache("sub-01", name), cache_path("sub-01"))
            self.assertEqual(generalization_dir("sub-01", name), RUNS / "sub-01" / "generalization" / name)

    def test_cache_is_published_only_once(self):
        beta = np.ones((1, 2), dtype=np.float32)
        reps = np.array([1])
        arrays = ReplicationArrays("sub-01", ("ses-01",), np.array(["a"]), beta, reps,
                                   np.array(["b"]), beta, reps, 2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fold.npz"
            arrays.save_new(path)
            arrays.train_image = np.array(["c"])
            with self.assertRaises(FileExistsError):
                arrays.save_new(path)
            self.assertEqual(ReplicationArrays.load(path).train_image.tolist(), ["a"])

    def test_existing_run_is_preserved(self):
        with TemporaryDirectory() as tmp, patch("laion_pipeline.generalize.RUNS", Path(tmp)), \
                patch("torch.cuda.is_available", return_value=True):
            root = generalization_dir("sub-01", "cluster_k5_3")
            root.mkdir(parents=True)
            log = root / "train.log"
            log.write_text("partial run")
            with self.assertRaises(FileExistsError):
                run("sub-01", "cluster_k5_3", 100)
            self.assertEqual(log.read_text(), "partial run")
            self.assertEqual(list(root.iterdir()), [log])

    def test_queue_records_failure_and_continues_without_touching_existing_runs(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            jobs = [dict(subject="sub-03", split=s, gpu=0) for s in ("tau", "ood", "random_0")]
            (path / "plan.json").write_text(json.dumps({"jobs": jobs}))
            (path / "tau").mkdir()
            with patch("laion_pipeline.generalization_queue.generalization_dir", side_effect=lambda _, s: path / s), \
                 patch("laion_pipeline.generalization_queue.completed"), \
                 patch("laion_pipeline.generalization_queue.subprocess.run") as launch:
                launch.side_effect = [CompletedProcess([], 1), CompletedProcess([], 0)]
                worker(path, 0)
            events = [json.loads(s) for s in (path / "gpu0.jsonl").read_text().splitlines()]
            self.assertEqual([e["status"] for e in events],
                             ["skipped_complete", "running", "failed", "running", "complete"])
            self.assertIn("exit 1", events[2]["reason"])
            self.assertEqual(launch.call_count, 2)
            self.assertFalse((path / "report").exists())

    def test_final_report_weights_subjects_and_folds_equally(self):
        jobs = [dict(subject=name, split=s, n_train=100, n_test=20 + i)
                for name in SUBJECTS for i, s in enumerate(SPLITS)]

        def scores(job):
            value = SUBJECTS.index(job["subject"]) + SPLITS.index(job["split"]) / 100
            return dict(pearson_r2=value, ols_r2=-value)

        with TemporaryDirectory() as tmp, patch("laion_pipeline.generalization_queue.completed", side_effect=scores):
            out = Path(tmp)
            summarize(jobs, out)
            group = pd.read_csv(out / "report/group.csv").set_index("family")
            self.assertEqual(len(pd.read_csv(out / "report/folds.csv")), 60)
            self.assertEqual(len(pd.read_csv(out / "report/subjects.csv")), 20)
            self.assertAlmostEqual(group.loc["random", "pearson_r2"], 2.02)
            self.assertAlmostEqual(group.loc["cluster_k5", "ols_r2"], -2.07)


if __name__ == "__main__":
    unittest.main(verbosity=2)
