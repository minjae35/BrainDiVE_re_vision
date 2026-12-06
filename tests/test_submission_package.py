import hashlib
import re
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile
from unittest.mock import patch
from braindive_site import path as site_path

from references.readiness import build_package, replay
from references.readiness.build_package import build
from references.readiness.replay import check


class SubmissionPackage(unittest.TestCase):
    def setUp(self):
        # The reviewed package includes private report fixtures outside Git.
        self.root = site_path("workspace") / "test-fixtures"
        readiness = self.root / "references/readiness"
        self.enterContext(patch.multiple(build_package, ROOT=self.root, HERE=readiness))
        self.enterContext(patch.multiple(replay, HERE=readiness, REF=readiness.parent, DATA=readiness/"data"))

    def test_report_links_and_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "review.zip"
            build(target)
            with self.assertRaises(FileExistsError):
                build(target)
            with ZipFile(target) as arc:
                names = set(arc.namelist())
                for line in arc.read("SHA256SUMS").decode().splitlines():
                    digest, name = line.split("  ", 1)
                    self.assertEqual(digest, hashlib.sha256(arc.read(name)).hexdigest())
                report = self.root / "references/final_report/README.md"
                for link in re.findall(r'\]\(([^\s)]+)\)', report.read_text()):
                    if "://" not in link:
                        self.assertIn((report.parent / link).resolve().relative_to(self.root).as_posix(), names)
                self.assertFalse(any(n.startswith(("runs/", "cache/", ".git/")) for n in names))
                self.assertTrue({"references/readiness/replay.py","references/readiness/files.txt"} <= names)

    def test_reviewer_numbers(self):
        check()
