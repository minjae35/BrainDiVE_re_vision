import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

import download as d
import download_fast as fast
import test_download as legacy


class Parallel(unittest.TestCase):
    setUp = legacy.Audit.setUp
    response = legacy.Audit.response

    def run_transfer(self, n="4", opener=None, rows=None, engine=None):
        engine = engine or fast.Transfer(n)
        engine.transport = SimpleNamespace(open=opener or self.response)
        d.recover_copy(self.w, self.a, None)
        d.process(
            self.a,
            self.b,
            rows or [self.row],
            False,
            self.w,
            timings=True,
            engine=engine,
        )
        return engine

    def seed(self, name="0", data=b"abcd"):
        with d.directory(self.w, "version/data/.ranges-file", True) as cache:
            d.save_private(cache, name, data)

    def test_parallel_out_of_order_and_worker_guard(self):
        barrier = threading.Barrier(3, timeout=5)
        guards = set()

        def guard():
            guards.add(threading.get_ident())

        def simultaneous(req, timeout):
            self.assertIs(d.GUARD.get(), guard)
            barrier.wait()
            if req.get_header("Range").startswith("bytes=0-"):
                time.sleep(0.01)
            return self.response(req, timeout)

        token = d.GUARD.set(guard)
        try:
            engine = self.run_transfer(opener=simultaneous)
        finally:
            d.GUARD.reset(token)
        self.assertGreaterEqual(len(guards), 4)
        self.assertCountEqual(self.calls, [0, 4, 8])
        self.assertEqual(self.final.read_bytes(), self.data)
        self.assertEqual(engine.meter.available, 12)
        self.assertEqual(
            (self.work / "manifest.tsv").read_bytes(),
            (self.root / "manifest.tsv").read_bytes(),
        )
        d.process(self.a, self.b, [self.row], True, self.w)

    def test_all_fixed_connection_limits(self):
        for n in (1, 2, 4, 8):
            payload = bytes(range(64))
            row = dict(
                self.row,
                bytes="64",
                etag=hashlib.md5(payload).hexdigest(),
                relative_path=f"concurrency/{n}/data",
            )
            engine = fast.Transfer(str(n))
            barrier = threading.Barrier(n, timeout=4)
            lock = threading.Lock()
            active = peak = 0

            def opener(req, timeout):
                nonlocal active, peak
                with lock:
                    active += 1
                    peak = max(peak, active)
                start, end = map(int, req.get_header("Range")[6:].split("-"))
                if start < 4 * n:
                    barrier.wait()
                with lock:
                    active -= 1
                res = io.BytesIO(payload[start : end + 1])
                res.status = 206
                res.geturl = lambda: req.full_url
                res.headers = {
                    "ETag": '"' + row["etag"] + '"',
                    "Content-Length": str(end - start + 1),
                    "Content-Range": f"bytes {start}-{end}/64",
                }
                return res

            engine.transport = SimpleNamespace(open=opener)
            meter = engine.progress([row], False)
            engine.begin_file(row)
            with d.stage_parent(self.w, Path(row["relative_path"]), True) as stage:
                engine.acquire(self.w, stage, self.a, row, meter, None)
            self.assertEqual(peak, n)
            self.assertEqual((self.root / row["relative_path"]).read_bytes(), payload)

    def test_resume_partial_and_legacy_assembled(self):
        self.seed()
        self.assertEqual(self.run_transfer().meter.wire, 8)
        self.assertCountEqual(self.calls, [4, 8])
        self.assertFalse((self.work / self.row["relative_path"]).exists())
        with d.directory(self.w, "other", True) as parent:
            d.save_private(parent, "data", self.data)
        second = dict(self.row, relative_path="other/data")
        # Verify legacy staging without modifying the first manifest pair.
        with d.directory(self.a, "other-fixture", True) as root, d.directory(
            self.w, "isolated", True
        ) as work:
            with d.directory(work, "other", True) as parent:
                d.save_private(parent, "data", self.data)
            engine = fast.Transfer("auto")
            engine.transport = SimpleNamespace(
                open=lambda *a, **kw: self.fail("assembled object refetched")
            )
            with patch.object(d, "ROOT", self.root / "other-fixture"):
                d.process(root, self.b, [second], False, work, engine=engine)
            self.assertEqual(engine.meter.wire, 0)

    def test_retry_rolls_back_inflight_bytes(self):
        attempts = []

        def short_once(req, timeout):
            resp = self.response(req, timeout)
            if req.get_header("Range") == "bytes=0-3" and not attempts:
                attempts.append(True)
                resp.truncate(2)
            return resp

        e = self.run_transfer(n="1", opener=short_once)
        self.assertEqual(e.meter.wire, 14)
        self.assertEqual(e.meter.new_bytes, 12)
        self.assertEqual(e.meter.available, 12)
        self.assertFalse(e.meter.inflight)

    def test_412_retains_cache_without_retry(self):
        self.seed()
        seen = []

        def changed(req, timeout):
            seen.append(req.get_header("Range"))
            raise HTTPError(req.full_url, 412, "changed", {}, None)

        with self.assertRaises(HTTPError):
            self.run_transfer(n="1", opener=changed)
        self.assertEqual(seen, ["bytes=4-7"])
        self.assertFalse(self.final.exists())
        self.assertEqual(self.run_transfer().meter.wire, 8)

    def test_corrupt_cached_and_historic_hash_never_published(self):
        self.seed(data=b"xxxx")
        with self.assertRaisesRegex(ValueError, "Pinned ETag"):
            self.run_transfer()
        self.assertFalse(self.final.exists())
        cache = (self.work / self.row["relative_path"]).parent / ".ranges-file"
        self.assertEqual((cache / "0").read_bytes(), b"xxxx")
        (cache / "0").write_bytes(b"abcd")
        self.row["historic_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Historical SHA"):
            self.run_transfer()
        self.assertFalse(self.final.exists())

    def test_wrong_headers_and_multipart_geometry(self):
        def wrong(req, timeout):
            res = self.response(req, timeout)
            res.headers["Content-Range"] = "bytes 0-0/12"
            return res

        with self.assertRaisesRegex(ValueError, "Invalid range"):
            self.run_transfer(opener=wrong)
        parts = b"".join(hashlib.md5(self.data[i : i + 4]).digest() for i in (0, 4, 8))
        self.row["etag"] = hashlib.md5(parts).hexdigest() + "-3"
        head_ok = False

        def multipart(req, timeout):
            if req.get_method() != "HEAD":
                return self.response(req, timeout)
            self.assertEqual(req.get_header("If-match"), '"' + self.row["etag"] + '"')
            res = io.BytesIO()
            res.geturl = lambda: req.full_url
            res.status = 200
            res.headers = {
                "ETag": req.get_header("If-match"),
                "Content-Length": "4",
                "x-amz-mp-parts-count": "3" if head_ok else "2",
            }
            return res

        with patch.object(d, "PART", 4):
            with self.assertRaisesRegex(ValueError, "geometry"):
                self.run_transfer(opener=multipart)
            head_ok = True
            self.run_transfer(opener=multipart)
        self.assertEqual(self.final.read_bytes(), self.data)

    def test_copy_failure_preserves_ranges_without_assembly(self):
        with patch.object(
            d, "copy_verified", side_effect=OSError("quota")
        ), self.assertRaises(OSError):
            self.run_transfer()
        staged = self.work / self.row["relative_path"]
        self.assertFalse(staged.exists())
        self.assertEqual(
            sorted(p.name for p in (staged.parent / ".ranges-file").iterdir()),
            ["0", "4", "8"],
        )
        self.assertFalse(self.final.exists())
        self.assertEqual(self.run_transfer().meter.wire, 0)

    def test_checked_range_identity_between_passes(self):
        copy = d.copy_verified

        def swapped(*args, **kwargs):
            r = (self.work / self.row["relative_path"]).parent / ".ranges-file/0"
            r.unlink()
            r.write_bytes(b"abcd")
            r.chmod(0o600)
            return copy(*args, **kwargs)

        with patch.object(d, "copy_verified", swapped), self.assertRaisesRegex(
            ValueError, "Cached range changed"
        ):
            self.run_transfer()
        self.assertFalse(self.final.exists())

    def test_auto_real_completions_only_and_persisted_choice(self):
        rows = [
            dict(self.row, group="GLM_audit", relative_path=f"glm/{i}.h5")
            for i in range(10)
        ]
        data = (3, 2, 1.04, 1, 1, 1.04, 2, 3)
        engine = fast.Transfer("auto")
        with patch.object(fast, "GIB", 10):
            meter = engine.progress(rows, True)
            engine.begin_file(rows[0])
            engine.trial(self.w, rows[0], False)
            self.assertFalse(engine.sample)
            for i, r in enumerate(rows[:8]):
                engine.begin_file(r)
                engine.trial(self.w, r, True)
                self.assertEqual(engine.workers, fast.TRIALS[i])
                meter.new_bytes += 12
                engine.row_started = time.monotonic() - data[i]
                engine.end_file(r, meter)
            self.assertEqual(engine.workers, 4)
            restart = fast.Transfer("auto")
            restart.progress(rows, False)
            restart.trial(self.w, rows[8], True)
            self.assertEqual(restart.workers, 4)
            self.assertFalse(restart.sample)
            self.assertEqual(len(restart.samples), 8)

    def test_shared_hardlink_and_collision(self):
        self.seed()
        cache = (self.work / self.row["relative_path"]).parent / ".ranges-file"
        os.link(cache / "0", self.work / "foreign")
        with self.assertRaisesRegex(ValueError, "Invalid cached range"):
            self.run_transfer()
        self.assertTrue((cache / "0").samefile(self.work / "foreign"))
        (self.work / "foreign").unlink()
        publish = d.publish

        def collide(fd, name, f, dest):
            if dest == self.final.name:
                self.final.write_bytes(b"keep")
            return publish(fd, name, f, dest)

        with patch.object(d, "publish", collide), self.assertRaises(FileExistsError):
            self.run_transfer()
        self.assertEqual(self.final.read_bytes(), b"keep")
        self.assertEqual((cache / "0").read_bytes(), b"abcd")

    def test_partially_received_eta_before_publication(self):
        p = fast.Meter([self.row], True, {})
        p.eta.history["local", True, True].append((1.2, 12))
        with contextlib.redirect_stdout(io.StringIO()) as output, p.receiving():
            p.received_block(0, 3)
            p.show("receiving", True)
        text = output.getvalue()
        self.assertIn("25.000% received/available | 0.000% verified", text)
        self.assertIn("receive ", text)
        self.assertNotIn("calibrating", text)

    def test_keepalive_using_http_pool_and_simulated_socket(self):
        # Exercise urllib3's actual response and connection return paths without a network.
        import urllib3.connection

        connects = []

        class Socket:
            def sendall(self, data):
                pass

            def settimeout(self, *args):
                pass

            def close(self):
                pass

            def makefile(self, *args, **kwargs):
                return io.BytesIO(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nabcd")

        def connect(conn):
            connects.append(conn)
            conn.sock = Socket()
            conn.is_verified = True

        with patch.object(fast, "proxy_bypass", return_value=True), patch.object(
            urllib3.connection.HTTPSConnection, "connect", connect
        ), patch("urllib3.connectionpool.is_connection_dropped", return_value=False):
            transport = fast.Transport()
            try:
                for method in ("HEAD", "GET", "GET"):
                    with transport.open(
                        Request(d.ENDPOINT + "data", method=method), 10
                    ) as resp:
                        if method == "GET":
                            self.assertEqual(resp.read(4), b"abcd")
            finally:
                transport.close()
        self.assertEqual(len(connects), 1)

    def test_crash_after_final_link_resume_without_get_or_assembly(self):
        with d.directory(self.b, "datasets/LAION-fMRI/laion_fmri_data", True):
            pass
        pid = os.fork()
        if not pid:
            try:
                publish = d.publish

                def stop_at_final(fd, tmp, f, name):
                    publish(fd, tmp, f, name)
                    if name == self.final.name:
                        os._exit(83)

                with patch.object(d, "publish", stop_at_final):
                    self.run_transfer()
            finally:
                os._exit(84)
        self.assertEqual(os.waitpid(pid, 0)[1], 83 << 8)
        self.assertEqual(self.final.stat().st_nlink, 2)
        staged = self.work / self.row["relative_path"]
        self.assertFalse(staged.exists())
        self.assertEqual(len(list((staged.parent / ".ranges-file").iterdir())), 3)
        engine = fast.Transfer("auto")
        engine.transport = SimpleNamespace(
            open=lambda *a, **k: self.fail("unexpected GET")
        )
        d.execute("download", self.a, self.b, [self.row], self.w, engine=engine)
        self.assertEqual(self.final.read_bytes(), self.data)
        self.assertEqual(self.final.stat().st_nlink, 1)
        self.assertFalse((staged.parent / ".ranges-file").exists())

    def test_new_cli_uses_original_preflight_lock_and_verify(self):
        mount = self.root / "export"
        (mount / "mb4882").mkdir(parents=True, mode=0o700)
        mount.chmod(0o700)
        (mount / "datasets/LAION-fMRI/laion_fmri_data").mkdir(parents=True)
        root = mount / "mb4882/datasets/LAION-fMRI_supplement"
        old = os.umask(0o077)
        self.addCleanup(os.umask, old)
        with patch.object(d, "MOUNT", mount), patch.object(
            d, "ROOT", root
        ), patch.object(d, "mount_check"), patch.object(
            d, "report_quota"
        ), patch.object(
            d.subprocess, "check_output", return_value="rw,local_lock=none"
        ), patch.object(
            d, "load_plan", return_value=[self.row]
        ), patch.object(
            fast,
            "Transport",
            return_value=SimpleNamespace(open=self.response, close=lambda: None),
        ):
            with d.workspace("check"), self.assertRaises(BlockingIOError), patch(
                "sys.argv", ["download_fast.py", "download", "--connections", "auto"]
            ):
                d.main(fast.Transfer)
            for action in ("check", "download", "verify"):
                with patch(
                    "sys.argv",
                    ["download_fast.py", action, "--connections", "2", "--timings"],
                ):
                    d.main(fast.Transfer)
        self.assertEqual((root / self.row["relative_path"]).read_bytes(), self.data)
        self.assertCountEqual(self.calls, [0, 4, 8])

    def test_committed_files_are_checked_and_reused(self):
        engine = self.run_transfer()
        expected = self.final.stat()
        engine = self.run_transfer(
            n="8", opener=lambda *a, **kw: self.fail("unexpected network call")
        )
        self.assertEqual(engine.meter.wire, 0)
        self.assertTrue(os.path.samestat(self.final.stat(), expected))
        self.assertEqual(engine.meter.available, 12)
        self.final.write_bytes(b"no longer OK")
        with self.assertRaises(ValueError):
            self.run_transfer(
                opener=lambda *a, **kw: self.fail("unexpected network call")
            )


class EstimateTests(unittest.TestCase):
    def test_tiny_sidecar_fixed_cost_does_not_scale_with_large_remaining_bytes(self):
        size = 1_295_407_596

        def row(key, n):
            return {"relative_path": key, "bytes": str(n)}

        h5, json1, json2 = (
            row("first.h5", size),
            row("one.json", 586),
            row("two.json", 586),
        )
        future = [row(str(i), size) for i in range(112)]
        eta = fast.RemainingTime([h5, json1, json2, *future], {})
        eta.finish(h5, size, 72, 43)
        eta.finish(json1, 586, 0.4, 0.2)
        eta.path = future[0]["relative_path"]
        self.assertEqual(eta.estimate(0, 0, 0), "8064s (receive 4816s + local 3248s)")
        # First half of current file received; post-receive work remains.
        self.assertEqual(
            eta.estimate(size // 2, 21.5, 0), "8043s (receive 4795s + local 3248s)"
        )

    def test_no_extrapolation_without_a_comparable_large_sample(self):
        small = {"relative_path": "sidecar", "bytes": "586"}
        big = {"relative_path": "model", "bytes": str(1 << 30)}
        eta = fast.RemainingTime([small, big], {})
        eta.finish(small, 586, 0.4, 0.1)
        eta.path = "model"
        self.assertIn(
            "awaiting large copy/verify, large receive", eta.estimate(0, 0.5, 0)
        )

    def test_large_receive_weights_bytes_and_uses_current_pool_size(self):
        gib = 1 << 30
        rows = [
            {"relative_path": str(i), "bytes": str(size * gib)}
            for i, size in enumerate([1, 1, 2, 1])
        ]
        eta = fast.RemainingTime(rows, {})
        eta.workers = 1
        eta.finish(rows[0], gib, 130, 100)
        eta.workers = 8
        eta.finish(rows[1], gib, 60, 30)
        eta.finish(rows[2], 2 * gib, 90, 30)
        eta.path = "3"
        self.assertEqual(eta.estimate(0, 0, 0), "50s (receive 20s + local 30s)")

    def test_rechecks_and_resumed_ranges_have_separate_costs(self):
        size = 1 << 30
        rows = [{"relative_path": str(i), "bytes": str(size)} for i in range(4)]
        credits = {"0": size, "2": size, "3": size // 2}
        eta = fast.RemainingTime(rows, credits)
        eta.finish(rows[0], 0, 3, 0)
        eta.finish(rows[1], size, 72, 42)
        eta.path = "2"
        self.assertEqual(eta.estimate(0, 0, 2), "52s (receive 21s + local 31s)")
        # An overlong current recheck cannot subtract time from another file.
        self.assertEqual(eta.estimate(0, 0, 20), "51s (receive 21s + local 30s)")
