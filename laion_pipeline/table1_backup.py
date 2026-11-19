"""Incremental, read-back-verified copy of Table 1 inputs and closed attempts."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

from laion_pipeline.table1_generation import AUDIT, CATEGORIES, EXTENSION, OUT, PROJECT, ROOT, SUBJECTS


def files(quiescent):
    for line in (AUDIT / "frozen_inputs.sha256").read_text().splitlines():
        yield PROJECT / line.split(maxsplit=1)[1].strip()
    for subject in SUBJECTS:
        for target in CATEGORIES:
            for seed in range(100 if target in ("body", "text") else 25):
                folder = (ROOT if seed < 25 else EXTENSION) / subject / target / f"{seed:04d}"
                yield folder / "image.png"
                yield folder / "record.json"
    for folder in OUT.glob("gamma*/*/*/*/attempt-*"):
        if quiescent or (folder / "record.json").exists() or (folder / "failure.txt").exists():
            yield from (p for p in folder.iterdir() if p.is_file())
    if quiescent:
        yield from (OUT / "logs").glob("*")


def copy_batch(project, paths, destination, ledger, verify_all=False):
    known = {}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            known.update(json.loads(line))
    batch = {}
    for p in paths:
        key = p.relative_to(project).as_posix()
        st = p.stat()
        signature = [st.st_size, st.st_mtime_ns]
        if key in known and known[key] != signature:
            raise RuntimeError(f"previously backed-up source changed: {key}")
        if verify_all or key not in known:
            batch[key] = signature
    if batch:
        with NamedTemporaryFile(dir=ledger.parent, mode="w") as listed:
            listed.writelines(k + "\n" for k in sorted(batch))
            listed.flush()
            args = [str(project), destination, "--files-from-raw", listed.name, "--no-traverse"]
            subprocess.run(["rclone", "copy", *args, "--immutable", "--checksum"], check=True)
            subprocess.run(["rclone", "check", *args, "--one-way", "--download"], check=True)
        for key, signature in batch.items():
            st = (project / key).stat()
            if [st.st_size, st.st_mtime_ns] != signature:
                raise RuntimeError(f"source changed during backup: {key}")
        with ledger.open("a") as out:
            out.write(json.dumps(batch) + "\n")
            out.flush()
            os.fsync(out.fileno())
    return len(batch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", help="approved private remote:path or mounted persistent directory")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--quiescent", action="store_true", help="include stopped attempts and closed logs")
    parser.add_argument("--verify-all", action="store_true")
    opts = parser.parse_args()
    if opts.watch and opts.quiescent:
        parser.error("close the workers before taking a quiescent snapshot")
    dest = opts.destination
    if ":" not in dest:
        path = Path(dest)
        if not path.is_absolute() or not path.is_dir() or path.stat().st_dev == OUT.stat().st_dev:
            parser.error("local destination must be an existing directory on separate storage")
    state = OUT / "backup"
    state.mkdir(exist_ok=True)
    ledger = state / (hashlib.sha256(dest.encode()).hexdigest() + ".jsonl")
    with (state / "copy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            count = copy_batch(PROJECT, files(opts.quiescent), dest, ledger, opts.verify_all)
            print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "verified files", count, flush=True)
            if not opts.watch:
                break
            time.sleep(300)
