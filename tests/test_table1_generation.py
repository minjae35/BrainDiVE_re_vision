import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from laion_pipeline.replication import CATEGORIES, SUBJECTS
from laion_pipeline.table1_generation import grid, run_candidate


class Table1Generation(unittest.TestCase):
    def test_two_workers_cover_exactly_the_new_keys(self):
        shards = [{(s, t, g, i) for s, t, g, seeds in grid(w) for i in seeds} for w in (0, 1)]
        self.assertEqual([len(shard) for shard in shards], [10375, 10375])
        self.assertTrue(shards[0].isdisjoint(shards[1]))
        new = shards[0] | shards[1]
        for subject in SUBJECTS:
            for target in CATEGORIES:
                old = 25 if target in ("scene", "face") else 100
                self.assertEqual({i for s, t, g, i in new if (s, t, g) == (subject, target, 100)},
                                 set(range(old, 100)))
                self.assertEqual({i for s, t, g, i in new if (s, t, g) == (subject, target, 130)},
                                 set(range(1000)))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.identity = dict(subject="sub-01", target="face", seed=4, clip_guidance_scale=130,
                             latent_sha256="test digest")

    def sample(self, passed=True):
        trace = [dict(index=i, delta_finite=True, delta_nonzero=True, delta_norm=1,
                      response=1, loss=-1) for i in range(50)]
        return dict(image=np.zeros((512, 512, 3), dtype=np.float32), seed=4, clip_guidance_scale=130,
                    passed=passed, steps=50, sag_scale=.75, cfg_scale=0, prompt="", trace=trace)

    def test_failure_retry_skip_and_corruption(self):
        with self.assertRaises(ValueError):
            run_candidate(self.folder, self.identity, lambda: self.sample(False), {})
        failure, = self.folder.glob("*/failure.txt")
        self.assertTrue(failure.with_name("image.png").exists())
        with self.assertRaisesRegex(ValueError, "identity changed"):
            run_candidate(self.folder, dict(self.identity, seed=5), self.fail, {})
        run_candidate(self.folder, self.identity, self.sample, {})
        self.assertTrue(failure.exists())
        record, = self.folder.glob("*/record.json")
        record.unlink()  # simulate interruption just before the atomic completion link
        run_candidate(self.folder, self.identity, self.fail, {})
        self.assertTrue(record.is_file())
        run_candidate(self.folder, self.identity, self.fail, {})
        record.with_name("image.png").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "damaged"):
            run_candidate(self.folder, self.identity, self.fail, {})

    def test_interrupted_attempt_is_retained(self):
        old = self.folder / "attempt-interrupted"
        old.mkdir()
        (old / "started.json").write_text(json.dumps(self.identity))
        (old / "record.pending").write_bytes(b"{")
        run_candidate(self.folder, self.identity, self.sample, {})
        self.assertEqual((old / "record.pending").read_bytes(), b"{")
        self.assertEqual(len(list(self.folder.glob("*/record.json"))), 1)
