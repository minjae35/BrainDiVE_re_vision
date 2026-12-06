import contextlib
import csv
import hashlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import download as d


class Audit(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        base = Path(t.name)
        self.root = base / "root"
        self.shared = base / "shared"
        self.work = base / "stage"
        for p in (self.root, self.shared, self.work):
            p.mkdir(mode=0o700)
        self.a = os.open(str(self.root), d.DIR)
        self.b = os.open(str(self.shared), d.DIR)
        self.w = os.open(self.work, d.DIR)
        self.addCleanup(os.close, self.w)
        self.addCleanup(os.close, self.a)
        self.addCleanup(os.close, self.b)
        self.data = b"abcdefghijkl"
        self.row = dict(
            group="test",
            version="fixture",
            s3_uri="s3://laion-fmri/data/file",
            bytes="12",
            etag=hashlib.md5(self.data).hexdigest(),
            last_modified="test",
            historic_sha256="",
            relative_path="version/data/file",
        )
        self.final = self.root / self.row["relative_path"]
        self.progress = d.Progress([self.row])
        self.calls = []
        for mock in (
            patch.object(d, "CHUNK", 4),
            patch.object(d, "ROOT", self.root),
            patch.object(d, "SHARED", self.shared),
            patch.object(d, "WORK", self.work),
            patch.object(d, "urlopen", self.response),
            patch.object(d.time, "sleep"),
            patch.object(d, "RESERVE", 0),
        ):
            mock.start()
            self.addCleanup(mock.stop)
        log = contextlib.redirect_stdout(io.StringIO())
        log.__enter__()
        self.addCleanup(log.__exit__, None, None, None)

    def response(self, req, timeout):
        self.assertEqual(req.get_header("If-match"), '"' + self.row["etag"] + '"')
        start, end = map(int, req.get_header("Range")[6:].split("-"))
        self.calls.append(start)
        r = io.BytesIO(self.data[start : end + 1])
        r.status = 206
        r.geturl = lambda: req.full_url
        r.headers = {
            "Content-Length": str(end - start + 1),
            "ETag": '"' + self.row["etag"] + '"',
            "Content-Range": "bytes {}-{}/12".format(start, end),
        }
        return r

    def run_action(self, verify=False):
        if not verify:
            d.recover_temps(self.w, [d.JOURNAL, "manifest.tsv"])
            d.recover_copy(self.w, self.a, None)
        d.process(self.a, self.b, [self.row], verify, self.w)

    def test_inventory(self):
        rows = d.load_plan()
        self.assertEqual(len({r["relative_path"] for r in rows}), 808)
        self.assertEqual(sum(bool(r["historic_sha256"]) for r in rows), 65)

    def test_complete_and_offline(self):
        self.run_action()
        self.run_action(True)
        self.assertEqual(self.calls, [0, 4, 8])
        self.assertEqual(self.final.read_bytes(), self.data)

    def test_resume(self):
        def stop(req, timeout):
            if req.get_header("Range").startswith("bytes=4-"):
                raise KeyboardInterrupt
            return self.response(req, timeout)

        with patch.object(d, "urlopen", stop), self.assertRaises(KeyboardInterrupt):
            self.run_action()
        self.assertFalse(self.final.exists())
        self.run_action()
        self.assertEqual(self.calls, [0, 4, 8])

    def test_no_clobber_race(self):
        with d.fresh(self.a) as (tmp, f):
            f.write(b"new")
            (self.root / "final").write_bytes(b"old")
            with self.assertRaises(FileExistsError):
                d.publish(self.a, tmp, f, "final")
        self.assertEqual((self.root / "final").read_bytes(), b"old")

    def test_hardlink(self):
        with d.directory(self.a, "version/data", True):
            pass
        victim = self.shared / "victim"
        victim.write_bytes(self.data)
        os.link(victim, self.final)
        with self.assertRaises(ValueError):
            self.run_action()
        self.assertEqual(victim.read_bytes(), self.data)

    def test_symlink_parent(self):
        (self.root / "version").symlink_to(self.shared)
        with self.assertRaises(OSError):
            self.run_action()
        self.assertFalse(list(self.shared.iterdir()))

    def test_traversal(self):
        for rel in ("../escape", "/abs", "a/../escape", "a//b"):
            with self.assertRaises(ValueError):
                d.safe_parts(rel)

    def test_wrong_range(self):
        def wrong(req, timeout):
            r = self.response(req, timeout)
            r.headers["Content-Range"] = "wrong"
            return r

        with patch.object(d, "urlopen", wrong), self.assertRaises(ValueError):
            self.run_action()
        self.assertFalse(self.final.exists())

    def test_sha_mismatch(self):
        self.row["historic_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.run_action()
        self.assertFalse(self.final.exists())

    def test_disk_full(self):
        with patch.object(
            d, "checked_space", side_effect=OSError("ENOSPC")
        ), self.assertRaises(OSError):
            self.run_action()
        self.assertFalse(self.calls)

    def test_corrupt_data(self):
        self.run_action()
        self.final.write_bytes(b"Z" * 12)
        with self.assertRaises(ValueError):
            self.run_action(True)

    def test_all_manifest_fields(self):
        self.run_action()
        p = self.root / "manifest.tsv"
        with p.open() as f:
            original = next(csv.DictReader(f, delimiter="\t"))
        for field in original:
            changed = dict(original)
            changed[field] += "X"
            p.write_bytes(d.manifest_bytes([changed]))
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_action(True)

    def test_shared_drift(self):
        p = self.shared / "data/file"
        p.parent.mkdir()
        p.write_bytes(self.data)
        self.run_action()
        self.assertFalse(self.calls)
        p.write_bytes(b"!" * 12)
        with self.assertRaises(ValueError):
            self.run_action(True)

    def test_multipart(self):
        with patch.object(d, "PART", 4):
            md = b"".join(hashlib.md5(self.data[i : i + 4]).digest() for i in (0, 4, 8))
            self.row["etag"] = hashlib.md5(md).hexdigest() + "-3"

            def head(req, timeout):
                if req.get_method() != "HEAD":
                    return self.response(req, timeout)
                r = io.BytesIO()
                r.geturl = lambda: req.full_url
                r.status = 200
                r.headers = {
                    "ETag": '"' + self.row["etag"] + '"',
                    "Content-Length": "4",
                    "x-amz-mp-parts-count": "3",
                }
                return r

            with patch.object(d, "urlopen", head):
                self.run_action()
                self.run_action(True)

    def test_missing_part_evidence(self):
        self.row["etag"] += "-3"

        def head(req, timeout):
            r = io.BytesIO()
            r.geturl = lambda: req.full_url
            r.status = 200
            r.headers = {}
            return r

        with patch.object(d, "urlopen", head), self.assertRaises(ValueError):
            self.run_action()
        self.assertFalse(self.final.exists())

    def test_retries(self):
        attempts = []

        def attempt():
            attempts.append(1)
            if len(attempts) < 3:
                raise EOFError

        d.retry(attempt)
        self.assertEqual(len(attempts), 3)
        with self.assertRaises(HTTPError):
            d.retry(
                lambda: (_ for _ in ()).throw(HTTPError("u", 412, "stale", {}, None))
            )

    def test_mount_rejection(self):
        for result in ("/ tmp ext4 rw", "/engram/nklab " + d.SOURCE + " nfs ro"):
            with patch.object(
                d.subprocess, "check_output", return_value=result
            ), self.assertRaises(ValueError):
                d.mount_check()

    def test_cached_range_symlink(self):
        cache = (self.work / self.row["relative_path"]).parent / (".ranges-" + self.final.name)
        with d.directory(self.w, "version/data", True):
            cache.mkdir(mode=0o700)
        victim = self.shared / "victim"
        victim.write_bytes(self.data[:4])
        (cache / "0").symlink_to(victim)
        with self.assertRaisesRegex(ValueError, "Unexpected staging file"):
            self.run_action()
        self.assertEqual(victim.read_bytes(), self.data[:4])

    def test_out_of_space_during_transfer(self):
        with patch.object(
            d, "checked_space", side_effect=[999, OSError("simulated ENOSPC")]
        ), self.assertRaises(OSError):
            self.run_action()
        self.assertEqual(self.calls, [0])
        self.assertFalse(self.final.exists())
        self.run_action()
        self.assertEqual(self.calls, [0, 4, 8])

    def test_quota_unavailable(self):
        with patch.object(d.subprocess, "run", side_effect=FileNotFoundError):
            d.report_quota()

    def test_verify_never_repairs(self):
        self.run_action()
        self.final.unlink()
        with self.assertRaises(ValueError):
            self.run_action(True)
        self.assertEqual(self.calls, [0, 4, 8])

    def test_cross_mount(self):
        (self.root / "sub").mkdir(mode=0o700)
        with patch.object(d, "mount_id", side_effect=[1, 2]), self.assertRaises(
            ValueError
        ):
            with d.directory(self.a, "sub"):
                pass

    def test_reject_group_writable_child(self):
        (self.root / "sub").mkdir()
        (self.root / "sub").chmod(0o770)
        with self.assertRaises(ValueError):
            with d.directory(self.a, "sub"):
                pass

    def test_axon_shared_datasets_and_private_root(self):
        datasets = self.root / "datasets"
        datasets.mkdir()
        datasets.chmod(0o770)
        with d.supplement_tree(self.a, True, True) as (container, root):
            self.assertTrue(os.path.samestat(os.fstat(container), datasets.stat()))
            self.assertEqual(os.fstat(root).st_mode & 0o777, 0o700)
        for mode, exception in ((0o770, False), (0o777, True), (0o772, True)):
            datasets.chmod(mode)
            with self.subTest(mode=mode, exception=exception), self.assertRaisesRegex(
                ValueError, "Unsafe datasets container"
            ), d.supplement_tree(self.a, False, exception):
                self.fail("accepted unsafe container")

    def test_axon_container_requires_matching_owner_and_group(self):
        datasets = self.root / "datasets"
        datasets.mkdir()
        datasets.chmod(0o770)
        original = os.fstat

        for field in (4, 5):  # uid, gid in os.stat_result
            def observed(fd):
                st = original(fd)
                if not os.path.samestat(st, datasets.stat()):
                    return st
                fields = list(st)
                fields[field] += 1
                return os.stat_result(fields)

            with self.subTest(field=field), patch.object(d.os, "fstat", observed), self.assertRaisesRegex(
                ValueError, "Unsafe datasets container"
            ), d.supplement_tree(self.a, True, True):
                self.fail("accepted unexpected identity")
        self.assertEqual(list(datasets.iterdir()), [])

    def test_axon_accepts_forced_0770_root_and_refuses_symlink(self):
        datasets = self.root / "datasets"
        datasets.mkdir()
        datasets.chmod(0o770)
        root = datasets / d.ROOT.name
        mkdir = os.mkdir

        def server_mkdir(name, mode, *, dir_fd):
            mkdir(name, mode, dir_fd=dir_fd)
            os.chmod(name, 0o770, dir_fd=dir_fd)

        with patch.object(d.os, "mkdir", server_mkdir), d.supplement_tree(self.a, True, True):
            self.assertEqual(root.stat().st_mode & 0o777, 0o770)
        self.assertEqual(list(root.iterdir()), [])
        root.rmdir()
        root.symlink_to(self.shared)
        with self.assertRaises(OSError), d.supplement_tree(self.a, True, True):
            self.fail("followed a replacement symlink")

    def test_server_widened_temp_mode_rejected_before_write(self):
        fdopen = os.fdopen

        def server_fdopen(fd, *args):
            os.fchmod(fd, 0o660)
            return fdopen(fd, *args)

        with patch.object(d.os, "fdopen", server_fdopen), self.assertRaisesRegex(
            ValueError, "Unsafe new temporary file.*0660"
        ), d.fresh(self.a):
            self.fail("exposed a writable handle")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_truncated_response(self):
        def short(req, timeout):
            r = self.response(req, timeout)
            r.truncate(2)
            return r

        with patch.object(d, "urlopen", short), self.assertRaises(EOFError):
            self.run_action()
        self.assertEqual(self.calls, [0] * 7)
        self.assertFalse(self.final.exists())

    def test_two_process_lock(self):
        import fcntl

        path = self.root / ".download.lock"
        with path.open("xb") as one, path.open("ab") as two:
            fcntl.flock(one, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                fcntl.flock(two, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_damaged_cached_bytes(self):
        with d.directory(self.w, "version/data/.ranges-file", True):
            pass
        ((self.work / self.row["relative_path"]).parent / ".ranges-file/0").write_bytes(b"xxxx")
        ((self.work / self.row["relative_path"]).parent / ".ranges-file/0").chmod(0o600)
        with self.assertRaisesRegex(ValueError, "Cached ranges failed"):
            self.run_action()
        self.assertFalse(self.final.exists())
        self.assertFalse((self.root / "manifest.tsv").exists())

    def test_permission_probe_and_space(self):
        (self.shared / "datasets/LAION-fMRI/laion_fmri_data").mkdir(parents=True)
        with patch.object(d, "checked_space", return_value=5000) as check:
            d.execute("check", self.a, self.b, [self.row], self.w)
        self.assertFalse(list(self.root.iterdir()))
        check.assert_any_call(self.w, 24)
        check.assert_any_call(self.a, 12)

    def test_cli_check_download_verify(self):
        mount = self.root / "export"
        home = mount / "mb4882"
        home.mkdir(parents=True, mode=0o700)
        mount.chmod(0o700)
        (mount / "datasets/LAION-fMRI/laion_fmri_data").mkdir(parents=True)
        root = home / "datasets/LAION-fMRI_supplement"
        old_umask = os.umask(0o077)
        self.addCleanup(os.umask, old_umask)
        with patch.object(d, "MOUNT", mount), patch.object(
            d, "ROOT", root
        ), patch.object(d, "load_plan", return_value=[self.row]), patch.object(
            d, "mount_check"
        ), patch.object(
            d, "report_quota"
        ), patch.object(d.subprocess, "check_output", return_value="rw,local_lock=none"):
            for action in ("check", "download", "verify"):
                with patch.object(d.sys, "argv", ["download.py", action]):
                    d.main()
        self.assertEqual(self.calls, [0, 4, 8])
        self.assertTrue((root / "manifest.tsv").is_file())

    def test_final_name_symlink(self):
        with d.directory(self.a, "version/data", True):
            self.final.symlink_to(self.shared / "absent")
        with self.assertRaises(OSError):
            self.run_action()
        self.assertFalse((self.shared / "absent").exists())

    def test_manifest_no_clobber(self):
        p = self.root / "manifest.tsv"
        p.write_bytes(b"original")
        with self.assertRaises(ValueError):
            self.run_action()
        self.assertEqual(self.calls, [])
        self.assertEqual(p.read_bytes(), b"original")

    def test_axon_exception_scoped(self):
        from types import SimpleNamespace as S

        export_name = "cu.app.adcu.zmbbi.kriegeskorte"
        groups = {413783138: export_name, 80: export_name, 81: "domain users", 82: "another lab"}
        mount = S(st_uid=0, st_gid=413783138, st_mode=0o40770)
        home = S(st_uid=os.getuid(), st_gid=81, st_mode=0o40770)
        with patch.object(
            d, "ROOT", Path("/engram/nklab/mb4882/datasets/LAION-fMRI_supplement")
        ), patch.object(
            d.os, "fstat", side_effect=lambda fd: mount if fd == 1 else home
        ), patch.object(
            d.pwd, "getpwuid", return_value=S(pw_name="mb4882")
        ), patch.object(
            d.grp,
            "getgrgid",
            side_effect=lambda gid: S(gr_name=groups[gid]),
        ):
            d.check_axon_exception(1, 2)
            mount.st_gid = 80
            with self.assertRaisesRegex(ValueError, "export GID"):
                d.check_axon_exception(1, 2)
            mount.st_gid = 413783138
            with patch.dict(groups, {413783138: export_name.upper()}):
                with self.assertRaisesRegex(ValueError, "export group"):
                    d.check_axon_exception(1, 2)
            home.st_gid = 82
            with self.assertRaisesRegex(ValueError, "personal group .gid=82, NSS='another lab'"):
                d.check_axon_exception(1, 2)
            home.st_gid = 81
            mount.st_mode = 0o40777
            with self.assertRaisesRegex(ValueError, "export mode"):
                d.check_axon_exception(1, 2)
            mount.st_mode = 0o40770
            with patch.object(d, "ROOT", Path("/engram/nklab/mb4882/other")):
                with self.assertRaisesRegex(ValueError, "supplement path"):
                    d.check_axon_exception(1, 2)

    def test_pin_across_runs_and_live_move(self):
        pins = self.root.parent / "control"
        pins.mkdir(mode=0o700)
        with patch.object(d, "PIN_DIR", pins):
            with d.pinned_namespace([(self.root, self.a)], True, "check"):
                pass
            with self.assertRaisesRegex(ValueError, "namespace changed"):
                with d.pinned_namespace([(self.root, self.a)], True, "download"):
                    self.root.rename(self.root.parent / "moved")
                    self.root.mkdir(mode=0o700)
                    d.GUARD.get()()
            fd = os.open(self.root, d.DIR)
            try:
                with self.assertRaisesRegex(ValueError, "registered identity"):
                    with d.pinned_namespace([(self.root, fd)], True, "check"):
                        pass
            finally:
                os.close(fd)

    def test_killed_after_final_link(self):
        pid = os.fork()
        if pid == 0:
            try:
                original = d.publish

                def kill_after_link(fd, tmp, f, name):
                    original(fd, tmp, f, name)
                    if name == self.final.name and self.final.exists():
                        os._exit(71)

                with patch.object(d, "publish", kill_after_link):
                    self.run_action()
            finally:
                os._exit(72)
        self.assertEqual(os.waitpid(pid, 0)[1], 71 << 8)
        self.assertEqual(self.final.stat().st_nlink, 2)
        with d.directory(self.b, "datasets/LAION-fMRI/laion_fmri_data", True):
            pass
        d.execute("download", self.a, self.b, [self.row], self.w)
        self.assertFalse(self.calls)
        self.assertEqual(self.final.stat().st_nlink, 1)
        self.assertEqual(set(self.final.parent.iterdir()), {self.final})
        self.run_action(True)

    def test_cached_space_credit(self):
        (self.shared / "datasets/LAION-fMRI/laion_fmri_data").mkdir(parents=True)
        with d.directory(self.w, "version/data/.ranges-file", True) as cache:
            with d.fresh(cache) as (tmp, out):
                out.write(self.data[:4])
                d.publish(cache, tmp, out, "0")
        with patch.object(d, "checked_space", return_value=999) as space:
            d.execute("check", self.a, self.b, [self.row], self.w)
        space.assert_any_call(self.w, 20)
        space.assert_any_call(self.a, 12)

    def test_edquot_keeps_completed_ranges(self):
        import errno

        with patch.object(
            d, "checked_space", side_effect=[100, OSError(errno.EDQUOT, "quota")]
        ), self.assertRaises(OSError):
            self.run_action()
        self.assertFalse(self.final.exists())
        self.run_action()
        self.assertEqual(self.calls, [0, 4, 8])

    def test_killed_after_range_link(self):
        pid = os.fork()
        if pid == 0:
            try:
                original = d.publish

                def kill_after_range(fd, tmp, f, name):
                    original(fd, tmp, f, name)
                    if name == "0":
                        os._exit(73)

                with patch.object(d, "publish", kill_after_range):
                    self.run_action()
            finally:
                os._exit(74)
        self.assertEqual(os.waitpid(pid, 0)[1], 73 << 8)
        self.run_action()
        self.assertEqual(self.calls, [4, 8])
        self.run_action(True)

    def test_unrelated_hardlink_not_recovered(self):
        from uuid import uuid4

        name = ".tmp-" + uuid4().hex
        foreign = self.shared / "foreign"
        foreign.touch(mode=0o600)
        os.link(foreign, self.root / name)
        d.recover_temps(self.a, ["manifest.tsv"])
        self.assertTrue((self.root / name).samefile(foreign))

    def test_group_storage_end_to_end(self):
        # Model a server that presents 0770 directories and 0660 files on Engram.
        mkdir, fdopen = os.mkdir, os.fdopen
        gid = self.root.stat().st_gid
        self.root.chmod(0o770)

        def under_root(fd):
            path = Path(os.readlink("/proc/self/fd/{}".format(fd)))
            return path == self.root or self.root in path.parents

        def group_mkdir(name, mode, *, dir_fd):
            mkdir(name, mode, dir_fd=dir_fd)
            if under_root(dir_fd):
                os.chmod(name, 0o770, dir_fd=dir_fd)

        def group_fdopen(fd, mode):
            if mode == "wb" and under_root(fd):
                os.fchmod(fd, 0o660)
            return fdopen(fd, mode)

        with patch.object(os, "mkdir", group_mkdir), patch.object(os, "fdopen", group_fdopen):
            d.preflight_copy(self.w, self.a, gid)
            self.assertFalse(self.calls)
            d.process(self.a, self.b, [self.row], False, self.w, gid)
            d.process(self.a, self.b, [self.row], True, self.w, gid)
        self.assertEqual(self.final.stat().st_mode & 0o777, 0o660)
        self.assertEqual((self.work / "manifest.tsv").stat().st_mode & 0o777, 0o600)
        self.assertEqual((self.work / "manifest.tsv").read_bytes(), (self.root / "manifest.tsv").read_bytes())
        self.assertFalse((self.work / self.row["relative_path"]).exists())
        self.assertFalse(list(self.root.rglob(".ranges-*")))

    def test_copy_quota_keeps_stage_and_skips_network_on_retry(self):
        import errno
        original = d.checked_space

        def quota(fd, size):
            if Path(os.readlink("/proc/self/fd/{}".format(fd))) == self.final.parent:
                raise OSError(errno.EDQUOT, "Engram quota")
            return original(fd, size)

        with patch.object(d, "checked_space", quota), self.assertRaises(OSError):
            self.run_action()
        staged = self.work / self.row["relative_path"]
        self.assertEqual(staged.read_bytes(), self.data)
        self.assertTrue((staged.parent / ".ranges-file/0").exists())
        self.assertFalse(self.final.exists())
        self.run_action()
        self.assertEqual(self.calls, [0, 4, 8])
        self.assertFalse(staged.exists())

    def test_final_readback_failure_retains_private_copy(self):
        original = d.inspect

        def reject(base, rel, *args):
            if base == self.a and rel == self.row["relative_path"] and self.final.exists():
                raise ValueError("simulated final read failure")
            return original(base, rel, *args)

        with patch.object(d, "inspect", reject), self.assertRaisesRegex(ValueError, "final read"):
            self.run_action()
        self.assertEqual((self.work / self.row["relative_path"]).read_bytes(), self.data)
        self.assertFalse((self.root / "manifest.tsv").exists())
        self.run_action()
        self.assertEqual(self.calls, [0, 4, 8])

    def test_untracked_engram_temp_preserved(self):
        unknown = self.root / (".tmp-" + "a" * 32)
        unknown.write_bytes(b"belongs to another operation")
        self.run_action()
        self.assertEqual(unknown.read_bytes(), b"belongs to another operation")

    def test_copy_collision_preserves_both_files(self):
        publish = d.publish

        def race(fd, temp, f, dest):
            if dest == self.final.name and self.final.parent.exists() and os.path.samestat(
                os.fstat(fd), self.final.parent.stat()
            ):
                self.final.write_bytes(b"keep this")
            publish(fd, temp, f, dest)

        with patch.object(d, "publish", race), self.assertRaises(FileExistsError):
            self.run_action()
        self.assertEqual(self.final.read_bytes(), b"keep this")
        self.assertEqual((self.work / self.row["relative_path"]).read_bytes(), self.data)
        self.assertFalse((self.root / "manifest.tsv").exists())

    def test_insecure_share_root_and_local_only_lock_rejected(self):
        with patch.object(d.subprocess, "check_output", return_value="rw,local_lock=flock"):
            with self.assertRaisesRegex(ValueError, "locking"), d.workspace("check"):
                self.fail("accepted a local-only lock")
        self.work.chmod(0o750)
        with patch.object(d.subprocess, "check_output", return_value="rw,local_lock=none"):
            with self.assertRaisesRegex(ValueError, "0700"), d.workspace("check"):
                self.fail("accepted a nonprivate staging root")

    def test_verify_checks_private_manifest(self):
        self.run_action()
        (self.work / "manifest.tsv").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Manifest differs"):
            self.run_action(True)

    def test_second_object_waits_for_first_engram_verification_and_cleanup(self):
        first_stage = self.work / self.row["relative_path"]
        second = dict(self.row, relative_path="other/data/file", s3_uri="s3://laion-fmri/new/file")
        request = d.request

        def receive(row, *args):
            if row is second:
                self.assertEqual(self.final.read_bytes(), self.data)
                self.assertFalse(first_stage.exists())
                self.assertFalse((first_stage.parent / ".ranges-file").exists())
            return request(row, *args)

        with patch.object(d, "request", receive):
            d.process(self.a, self.b, [self.row, second], False, self.w)
        d.process(self.a, self.b, [self.row, second], True, self.w)
        self.assertEqual(self.calls, [0, 4, 8, 0, 4, 8])

    def test_temp_writer_closed_before_unlink(self):
        unlink = os.unlink

        def check_closed(name, *, dir_fd):
            self.assertTrue(writer.closed)
            self.assertEqual(name, tmp)
            return unlink(name, dir_fd=dir_fd)

        with patch.object(os, "unlink", check_closed), d.fresh(self.a) as (tmp, writer):
            writer.write(b"probe")
            d.publish(self.a, tmp, writer, "published")
        self.assertEqual((self.root / "published").stat().st_nlink, 1)

    def test_staging_hardlink_still_stops_without_cleanup(self):
        staged = self.work / self.row["relative_path"]
        with d.stage_parent(self.w, Path(self.row["relative_path"]), True):
            pass
        staged.write_bytes(self.data)
        staged.chmod(0o600)
        alias = staged.parent / "unrelated"
        os.link(staged, alias)
        with self.assertRaisesRegex(ValueError, f"inode={staged.stat().st_ino}, links=2"):
            self.run_action()
        self.assertFalse(self.calls)
        self.assertTrue(staged.samefile(alias))
        self.assertFalse(self.final.exists())

    def test_kill_after_private_assembly_link(self):
        staged = self.work / self.row["relative_path"]
        pid = os.fork()
        if pid == 0:
            try:
                publish = d.publish

                def stop_at_stage(fd, name, f, dest):
                    publish(fd, name, f, dest)
                    if dest == staged.name and os.path.samestat(os.fstat(fd), staged.parent.stat()):
                        os._exit(81)

                with patch.object(d, "publish", stop_at_stage):
                    self.run_action()
            finally:
                os._exit(82)
        self.assertEqual(os.waitpid(pid, 0)[1], 81 << 8)
        self.assertEqual(staged.stat().st_nlink, 2)
        self.run_action()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.final.read_bytes(), self.data)
        self.assertFalse(staged.exists())

    def test_timings_exclude_nested_intervals(self):
        p = d.Progress([self.row], timings=True)
        with patch.object(d.time, "monotonic", side_effect=[0, 1, 3, 5, 8, 10]):
            with p.phase("staging"):
                with p.phase("S3"):
                    with p.phase("staging"):
                        pass
        self.assertEqual(p.seconds, {"staging": 5, "S3": 5})
        p.wire = 12
        with contextlib.redirect_stdout(io.StringIO()) as log:
            p.report_timings("file")
        self.assertIn("received 12 bytes", log.getvalue())
        self.assertFalse(p.seconds)

    def test_finalize_checks_pinned_json_and_publishes_without_touching_payload(self):
        row = dict(self.row, relative_path="version/file.json")
        path = self.root / row["relative_path"]
        with d.directory(self.a, "version", True) as parent:
            d.save_private(parent, path.name, self.data)
        before = d.stamp(path.stat())
        d.process(self.a, self.b, [row], False, self.w, finalize=True, s3_json="all")
        self.assertEqual(self.calls, [0])
        self.assertEqual(before, d.stamp(path.stat()))
        self.assertEqual((self.root / "manifest.tsv").read_bytes(), (self.work / "manifest.tsv").read_bytes())
        d.process(self.a, self.b, [row], True, self.w)
        self.assertEqual(self.calls, [0])

    def test_finalize_rejects_missing_and_changed_payload_without_download(self):
        with self.assertRaisesRegex(ValueError, "Missing/changed"):
            d.process(self.a, self.b, [self.row], False, self.w, finalize=True)
        with d.stage_parent(self.a, Path(self.row["relative_path"]), True) as parent:
            d.save_private(parent, self.final.name, b"x" * len(self.data))
        with self.assertRaisesRegex(ValueError, "Pinned ETag"):
            d.process(self.a, self.b, [self.row], False, self.w, finalize=True)
        self.assertFalse(self.calls)
        self.assertFalse((self.work / "manifest.tsv").exists())

    def test_finalize_rejects_changed_stamp_even_when_json_bytes_match(self):
        row = dict(self.row, relative_path="file.json")
        d.save_private(self.a, "file.json", self.data)
        def source(req, timeout):
            f = self.root / "file.json"
            st = f.stat()
            os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 2000000000))
            return self.response(req, timeout)
        with patch.object(d, "urlopen", source), self.assertRaisesRegex(ValueError, r"Input changed: file.json .*mtime_ns"):
            d.process(self.a, self.b, [row], False, self.w, finalize=True, s3_json="file.json")
        self.assertFalse((self.work / "manifest.tsv").exists())
        self.assertFalse((self.root / "manifest.tsv").exists())

    def test_finalize_refuses_s3_drift_and_conflicting_manifest(self):
        row = dict(self.row, relative_path="file.json")
        d.save_private(self.a, "file.json", self.data)
        error = HTTPError("fixture", 412, "object changed", {}, None)
        with patch.object(d, "urlopen", side_effect=error), self.assertRaisesRegex(ValueError, "412"):
            d.process(self.a, self.b, [row], False, self.w, finalize=True, s3_json="all")
        self.assertFalse((self.work / "manifest.tsv").exists())
        d.save_private(self.w, "manifest.tsv", b"previous")
        with self.assertRaisesRegex(ValueError, "Manifest differs"):
            d.process(self.a, self.b, [row], False, self.w, finalize=True)
        self.assertFalse((self.root / "manifest.tsv").exists())
        self.assertEqual((self.work / "manifest.tsv").read_bytes(), b"previous")

    def test_finalize_never_recovers_a_payload_journal(self):
        d.save_private(self.w, d.JOURNAL, b'{"rel":"version/file"}')
        with self.assertRaisesRegex(ValueError, "Pending payload"):
            d.execute("finalize", self.a, self.b, [self.row], self.w)
        self.assertTrue((self.work / d.JOURNAL).exists())

    def test_cli_finalizes_without_triggering_the_downloader(self):
        old_umask = os.umask(0o077)
        self.addCleanup(os.umask, old_umask)
        mount = self.root / "export"
        home = mount / "mb4882"
        home.mkdir(parents=True, mode=0o700)
        mount.chmod(0o700)
        (mount / "datasets/LAION-fMRI/laion_fmri_data").mkdir(parents=True)
        root = home / "datasets/LAION-fMRI_supplement"
        row = dict(self.row, relative_path="version/file.json")
        payload = root / row["relative_path"]
        payload.parent.mkdir(parents=True)
        payload.write_bytes(self.data)
        payload.chmod(0o600)
        with patch.object(d, "MOUNT", mount), patch.object(d, "ROOT", root), patch.object(
            d, "load_plan", return_value=[row]
        ), patch.object(d, "mount_check"), patch.object(d, "report_quota"), patch.object(
            d.subprocess, "check_output", return_value="rw,local_lock=none"
        ), patch.object(d, "download_file", side_effect=AssertionError("unexpected acquisition")):
            for argv in (["finalize", "--s3-json", row["relative_path"]], ["verify"]):
                with patch("sys.argv", ["download.py", *argv]):
                    d.main()
        self.assertEqual(self.calls, [0])
        self.assertEqual((root / "manifest.tsv").read_bytes(), (self.work / "manifest.tsv").read_bytes())
