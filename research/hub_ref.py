"""Maintain the exact revision bytes that the offline Hugging Face Hub reads."""
import argparse
import fcntl
import os
import re
import tempfile
from pathlib import Path


def ensure_main_ref(repo, revision):
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError(f'Invalid pinned revision: {revision!r}')
    expected = revision.encode('ascii')
    if not (repo/'snapshots'/revision).is_dir():
        raise FileNotFoundError(f'Missing pinned snapshot for {repo.name}: {revision}')
    refs = repo/'refs'
    refs.mkdir(exist_ok=True)
    fd = os.open(refs, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        ref = refs/'main'
        if ref.is_symlink() or (ref.exists() and not ref.is_file()):
            raise ValueError(f'Unexpected reference file: {ref}')
        if ref.exists():
            current = ref.read_bytes()
            if current == expected:
                return
            if current != expected + b'\n':
                raise ValueError(f'Conflicting HF ref: {ref}')
        with tempfile.NamedTemporaryFile(dir=refs, delete=False) as out:
            tmp = Path(out.name)
            try:
                out.write(expected)
                out.flush()
                os.fsync(out.fileno())
                os.replace(tmp, ref)
            finally:
                tmp.unlink(missing_ok=True)
    finally:
        os.close(fd)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('revision')
    args = parser.parse_args()
    ensure_main_ref(args.repo, args.revision)
