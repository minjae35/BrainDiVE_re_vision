import tempfile
import unittest
from pathlib import Path
from subprocess import CalledProcessError

from laion_pipeline.table1_backup import copy_batch
from laion_pipeline.table1_launch_check import first_job


class LaunchCheck(unittest.TestCase):
    def test_first_keys(self):
        self.assertEqual(first_job(0), ("sub-01", "face", 100, range(25, 26)))
        self.assertEqual(first_job(1), ("sub-01", "scene", 100, range(25, 26)))

    def test_backup_copies_only_new_files_and_detects_damage(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source, dest, ledger = root / "source", root / "backup", root / "receipts"
            source.mkdir()
            dest.mkdir()
            a, b = source / "a", source / "b"
            a.write_bytes(b"old")
            b.write_bytes(b"new")
            self.assertEqual(copy_batch(source, [a], str(dest), ledger), 1)
            self.assertEqual(copy_batch(source, [a, b], str(dest), ledger), 1)
            self.assertEqual(copy_batch(source, [a, b], str(dest), ledger), 0)
            (dest / "a").write_bytes(b"bad")
            with self.assertRaises(CalledProcessError):
                copy_batch(source, [a, b], str(dest), ledger, verify_all=True)
            self.assertEqual((dest / "a").read_bytes(), b"bad")
