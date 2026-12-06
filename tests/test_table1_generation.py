import json
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from laion_pipeline.replication import CATEGORIES, SUBJECTS
from laion_pipeline.table1_generation import ORIGINAL_CODE, grid, run_candidate
from braindive_site import REPO as PROJECT
from laion_pipeline.table1_provenance import ARCHIVED_PROTOCOL, ARCHIVED_WORKER, PROTOCOL_SHA256, verify_sources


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

    def test_archived_attempt_replays_without_relabeling(self):
        old = dict(self.identity, protocol_commit=ARCHIVED_PROTOCOL, worker_sha256=ARCHIVED_WORKER)
        new = dict(self.identity, protocol_sha256=PROTOCOL_SHA256, worker_sha256="current worker")
        run_candidate(self.folder, old, self.sample, {})
        record, = self.folder.glob("*/record.json")
        contents = record.read_bytes()
        record.unlink()
        run_candidate(self.folder, new, self.fail, {})
        self.assertEqual(record.read_bytes(), contents)
        run_candidate(self.folder, new, self.fail, {})
        for changes in (dict(worker_sha256="unknown"), dict(protocol_commit="unknown"),
                        dict(protocol_sha256=PROTOCOL_SHA256), dict(seed=5)):
            record.with_name("started.json").write_text(json.dumps({**old, **changes}))
            with self.assertRaisesRegex(ValueError, "identity changed"):
                run_candidate(self.folder, new, self.fail, {})
        record.with_name("started.json").write_text(json.dumps(new))
        with self.assertRaisesRegex(ValueError, "settings mismatch"):
            run_candidate(self.folder, new, self.fail, {})

    def test_retry_records_actual_worker(self):
        old = dict(self.identity, protocol_commit=ARCHIVED_PROTOCOL, worker_sha256=ARCHIVED_WORKER)
        new = dict(self.identity, protocol_sha256=PROTOCOL_SHA256, worker_sha256="current worker")
        with self.assertRaises(ValueError):
            run_candidate(self.folder, old, lambda: self.sample(False), {})
        run_candidate(self.folder, new, self.sample, {})
        record, = self.folder.glob("*/record.json")
        self.assertEqual(json.loads(record.with_name("started.json").read_text()), new)
        run_candidate(self.folder, new, self.fail, {})
        self.assertTrue(next(self.folder.glob("*/failure.txt")).is_file())

    def test_source_pins_without_git(self):
        roots = {"project": PROJECT, "original": ORIGINAL_CODE}
        manifest = Path("references/generation_audit/source_inputs.sha256")
        for path in [f"project/{manifest}", *(line.split()[1] for line in (PROJECT / manifest).read_text().splitlines())]:
            root, name = path.split("/", 1)
            dest = self.folder / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            if root == "project":
                # Exercise the archived protocol bytes even after main advances.
                dest.write_bytes(subprocess.check_output(
                    ["git", "show", "a9f208d1a664406759ee636de6da09400d27b45b:" + name], cwd=PROJECT))
            else:
                shutil.copyfile(roots[root] / name, dest)
        project, original = self.folder / "project", self.folder / "original"
        verify_sources(project, original)
        for path in [original / "encoder_model_vit.py", project / "laion_pipeline/table1_generation.py",
                     project / "references/generation_audit/protocol.md", project / manifest]:
            frozen = path.read_bytes()
            path.write_bytes(frozen + b" ")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_sources(project, original)
            path.write_bytes(frozen)
