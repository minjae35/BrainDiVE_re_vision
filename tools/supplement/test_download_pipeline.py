import csv
import hashlib
import errno
import io
import os
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import download as d
import download_fast as fast
import download_pipeline as pipe
import test_download as legacy


class PipelineTests(unittest.TestCase):
    setUp = legacy.Audit.setUp
    response = legacy.Audit.response

    def rows(self, n):
        return [
            dict(
                self.row,
                group="GLM_audit",
                s3_uri=f"s3://laion-fmri/data/{i}",
                relative_path=f"v/{i}.h5",
            )
            for i in range(n)
        ]

    def run_rows(self, rows, opener=None, mode="4"):
        e = pipe.Pipeline(mode)
        e.transport = SimpleNamespace(open=opener or self.response)
        with e.schedule(self.w, self.a, self.b, rows, None) as order:
            d.process(
                self.a, self.b, rows, False, self.w, engine=e, transfer_order=order
            )
        return e

    def test_download_next_while_verifying_and_only_two_slots(self):
        rows = self.rows(4)
        receiving = threading.Event()
        publishing = threading.Event()
        reached = set()
        original = fast.verify_and_copy

        def opener(req, timeout):
            i = int(req.full_url.rsplit("/", 1)[1])
            reached.add(i)
            if i == 1:
                receiving.set()
                self.assertTrue(publishing.wait(4))
            return self.response(req, timeout)

        main_thread = threading.get_ident()

        def verify(*args):
            self.assertEqual(threading.get_ident(), main_thread)
            if args[4] is rows[0]:
                self.assertTrue(receiving.wait(4))
                self.assertEqual(reached, {0, 1})
                self.assertFalse((self.root / rows[1]["relative_path"]).exists())
                publishing.set()
            return original(*args)

        with patch.object(fast, "verify_and_copy", verify):
            e = self.run_rows(rows, opener)
        self.assertEqual(e.meter.available, 48)
        self.assertEqual(e.meter.wire, 48)
        self.assertEqual(e.meter.done, 48)
        self.assertEqual(e.meter.files, 4)
        self.assertEqual(e.meter.jobs, {})
        d.process(self.a, self.b, rows, True, self.w)

    def test_prefetch_412_retains_completed_file_and_partial_ranges(self):
        rows = self.rows(2)
        cache_path = self.work / "v/.ranges-1.h5"
        with d.directory(self.w, "v/.ranges-1.h5", True) as fd:
            d.save_private(fd, "0", self.data[:4])

        def changed(req, timeout):
            if req.full_url.endswith("/1"):
                raise HTTPError(req.full_url, 412, "changed", {}, None)
            return self.response(req, timeout)

        with self.assertRaises(HTTPError):
            self.run_rows(rows, changed)
        self.assertEqual((self.root / "v/0.h5").read_bytes(), self.data)
        self.assertFalse((self.root / "v/1.h5").exists())
        self.assertFalse((self.work / "manifest.tsv").exists())
        self.assertEqual((cache_path / "0").read_bytes(), self.data[:4])
        self.calls.clear()
        self.run_rows(rows)
        self.assertCountEqual(self.calls, [4, 8])

    def test_prefetched_corruption_stops_before_publication_and_keeps_ranges(self):
        rows = self.rows(2)
        rows[1]["historic_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Historical SHA"):
            self.run_rows(rows)
        self.assertFalse((self.root / "v/1.h5").exists())
        self.assertEqual(len(list((self.work / "v/.ranges-1.h5").iterdir())), 3)
        self.assertFalse((self.work / "manifest.tsv").exists())

    def test_interrupted_publication_with_complete_prefetch_resumes_offline(self):
        rows = self.rows(2)
        pid = os.fork()
        if pid == 0:
            try:
                e = pipe.Pipeline("4")
                e.transport = SimpleNamespace(open=self.response)
                publish = d.publish

                def crash(fd, name, f, dest):
                    publish(fd, name, f, dest)
                    if dest == "0.h5":
                        e.future.result(timeout=4)
                        os._exit(76)

                with patch.object(d, "publish", crash), e.schedule(
                    self.w, self.a, self.b, rows, None
                ) as order:
                    d.process(
                        self.a,
                        self.b,
                        rows,
                        False,
                        self.w,
                        engine=e,
                        transfer_order=order,
                    )
            finally:
                os._exit(77)
        self.assertEqual(os.waitpid(pid, 0)[1], 76 << 8)
        self.assertEqual((self.root / "v/0.h5").stat().st_nlink, 2)
        self.assertEqual(len(list((self.work / "v/.ranges-1.h5").iterdir())), 3)
        d.recover_copy(self.w, self.a, None)
        self.run_rows(rows, lambda *a, **k: self.fail("unexpected GET after restart"))
        d.process(self.a, self.b, rows, True, self.w)

    def test_collision_never_overwrites_and_quota_failure_preserves_input(self):
        rows = self.rows(2)
        with patch.object(
            d, "copy_verified", side_effect=OSError(errno.EDQUOT, "quota")
        ), self.assertRaises(OSError):
            self.run_rows(rows)
        self.assertEqual(len(list((self.work / "v/.ranges-0.h5").iterdir())), 3)
        publish = d.publish

        def conflict(fd, name, handle, dest):
            if dest == "0.h5":
                (self.root / "v/0.h5").write_bytes(b"foreign")
            return publish(fd, name, handle, dest)

        with patch.object(d, "publish", conflict), self.assertRaises(FileExistsError):
            self.run_rows(rows)
        self.assertEqual((self.root / "v/0.h5").read_bytes(), b"foreign")
        self.assertFalse((self.root / "manifest.tsv").exists())

    def test_lookahead_skips_shared_and_assembled_without_get(self):
        rows = self.rows(4)
        with d.directory(self.b, "data", True) as fd:
            d.save_private(fd, "1", self.data)
        with d.directory(self.w, "v", True) as fd:
            d.save_private(fd, "3.h5", self.data)

        def opener(req, timeout):
            self.assertIn(req.full_url.rsplit("/", 1)[1], {"0", "2"})
            return self.response(req, timeout)

        self.run_rows(rows, opener)
        self.assertFalse((self.root / "v/1.h5").exists())
        d.process(self.a, self.b, rows, True, self.w)

    def test_global_limits_guard_and_no_socket_overlap_across_files(self):
        for n in (4, 8, 16):
            rows = [
                dict(r, relative_path=f"cap{n}/" + r["relative_path"], bytes=str(4 * n))
                for r in self.rows(2)
            ]
            payload = b"x" * (4 * n)
            for r in rows:
                r["etag"] = hashlib.md5(payload).hexdigest()
            barrier = threading.Barrier(n, timeout=5)
            lock = threading.Lock()
            active = set()

            def guard():
                pass

            def opener(req, timeout):
                self.assertIs(d.GUARD.get(), guard)
                start, end = map(int, req.get_header("Range")[6:].split("-"))
                key = (req.full_url, start)
                with lock:
                    active.add(key)
                    self.assertEqual(len({url for url, _ in active}), 1)
                    self.assertLessEqual(len(active), n)
                barrier.wait()
                with lock:
                    active.remove(key)
                res = io.BytesIO(payload[start : end + 1])
                res.status = 206
                res.geturl = lambda: req.full_url
                res.headers = {
                    "ETag": req.get_header("If-match"),
                    "Content-Length": str(end - start + 1),
                    "Content-Range": f"bytes {start}-{end}/{len(payload)}",
                }
                return res

            token = d.GUARD.set(guard)
            try:
                with d.directory(self.a, str(n), True) as root, d.directory(
                    self.w, str(n), True
                ) as work:
                    e = pipe.Pipeline(str(n))
                    e.transport = SimpleNamespace(open=opener)
                    with patch.object(d, "ROOT", self.root / str(n)), e.schedule(
                        work, root, self.b, rows, None
                    ) as order:
                        d.process(
                            root,
                            self.b,
                            rows,
                            False,
                            work,
                            engine=e,
                            transfer_order=order,
                        )
            finally:
                d.GUARD.reset(token)

    def test_auto_closed_windows_no_fetch_from_next_setting_and_canonical_manifest(
        self,
    ):
        rows = self.rows(20)
        rows[0]["group"] = "sidecar"
        copied = set()
        requests = []
        verify = fast.verify_and_copy

        def checked(*args):
            result = verify(*args)
            copied.add(args[4]["relative_path"])
            return result

        def opener(req, timeout):
            i = int(req.full_url.rsplit("/", 1)[1])
            if i in (4, 7, 10, 13, 16):
                self.assertIn(f"v/{i-1}.h5", copied)
            requests.append(i)
            return self.response(req, timeout)

        with patch.object(fast, "GIB", 10), patch.object(
            fast, "verify_and_copy", checked
        ):
            e = self.run_rows(rows, opener, mode="auto")
            self.assertEqual(
                [r["connections"] for r in e.trials.records], [4, 8, 16, 16, 8, 4]
            )
            self.assertTrue(
                all(r["bytes"] == 36 and len(r["paths"]) == 3 for r in e.trials.records)
            )
            with (self.root / "manifest.tsv").open() as f:
                self.assertEqual(
                    [r["relative_path"] for r in csv.DictReader(f, delimiter="\t")],
                    [r["relative_path"] for r in rows],
                )
            redo = self.run_rows(
                rows, lambda *a, **k: self.fail("unexpected network"), mode="auto"
            )
            self.assertEqual(redo.workers, e.workers)
            self.assertEqual(len(redo.trials.records), 6)
        d.process(self.a, self.b, rows, True, self.w)

    def test_staging_admission_for_two_files_before_any_requests(self):
        rows = self.rows(3)
        observed = []

        def space(fd, required):
            if os.path.samestat(os.fstat(fd), os.fstat(self.w)):
                observed.append(required)
                raise OSError(errno.ENOSPC, "space")
            return 100

        with patch.object(d, "checked_space", space), self.assertRaises(OSError):
            d.execute("check", self.a, self.b, rows, self.w, staging_slots=2)
        self.assertEqual(observed, [24])
        self.assertFalse(self.calls)

    def test_eta_overlaps_inflight_and_uses_current_unique_bytes(self):
        rows = self.rows(3)
        eta = fast.RemainingTime(rows, {})
        eta.history["net", True, 4].append((12, 12))
        eta.history["local", True, True].append((6, 12))
        eta.workers = 4
        # A finished fetching, has 4s local left; B is half received and C is cold.
        self.assertEqual(
            eta.estimate(6, 6, 2, network_path="v/1.h5", received={"v/0.h5": 12}),
            "24s (overlapped receive/verify estimate)",
        )

    def test_cli_preserves_single_writer_preflight_and_offline_verify(self):
        mount = self.root / "export"
        (mount / "mb4882").mkdir(parents=True, mode=0o700)
        mount.chmod(0o700)
        (mount / "datasets/LAION-fMRI/laion_fmri_data").mkdir(parents=True)
        root = mount / "mb4882/datasets/LAION-fMRI_supplement"
        rows = self.rows(3)
        old = os.umask(0o077)
        self.addCleanup(os.umask, old)
        with patch.object(d, "MOUNT", mount), patch.object(
            d, "ROOT", root
        ), patch.object(d, "mount_check"), patch.object(
            d, "report_quota"
        ), patch.object(
            d.subprocess, "check_output", return_value="rw,local_lock=none"
        ), patch.object(
            d, "load_plan", return_value=rows
        ), patch.object(
            fast,
            "Transport",
            return_value=SimpleNamespace(open=self.response, close=lambda: None),
        ) as transport:
            with d.workspace("download"), self.assertRaises(BlockingIOError), patch(
                "sys.argv", ["download_pipeline.py", "download"]
            ):
                d.main(pipe.Pipeline, pipe.CHOICES, staging_slots=2)
            for action in ("check", "download", "verify"):
                with patch(
                    "sys.argv",
                    [
                        "download_pipeline.py",
                        action,
                        "--connections",
                        "auto8",
                        "--timings",
                    ],
                ):
                    d.main(pipe.Pipeline, pipe.CHOICES, staging_slots=2)
            transport.assert_called_once_with(8)
            self.assertEqual(len(self.calls), 9)

    def test_interrupted_trial_cannot_bias_statistics(self):
        rows = self.rows(12)
        with patch.object(fast, "GIB", 10):
            t = pipe.Trials("auto")
            order = t.plan(self.w, rows, {})
            self.assertEqual(t.goal, 3)
            for i, row in enumerate(order[:3]):
                t.begin(row["relative_path"])
                t.finish(self.w, row, 8 if i == 1 else 12)
            self.assertFalse(t.records)
            self.assertEqual(t.workers, 4)
            for row in order[3:6]:
                t.begin(row["relative_path"])
                t.finish(self.w, row, 12)
            resume = pipe.Trials("auto")
            resume.plan(self.w, rows, {r["relative_path"]: 12 for r in rows[:6]})
            self.assertEqual(len(resume.records), 1)
            self.assertEqual(resume.workers, 8)
