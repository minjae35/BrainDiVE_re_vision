from pathlib import Path

import pytest
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

from hub_ref import ensure_main_ref


def test_offline_main_recovers_the_pinned_snapshot(tmp_path):
    revision = 'a' * 40
    repo = tmp_path/'models--timm--example'
    weight = repo/'snapshots'/revision/'model.safetensors'
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b'fixture')
    ref = repo/'refs/main'

    def locate(rev):
        return Path(hf_hub_download('timm/example', weight.name, revision=rev,
                                    cache_dir=str(tmp_path), local_files_only=True))

    ensure_main_ref(repo, revision)
    assert ref.read_bytes() == revision.encode('ascii')
    ref.write_bytes(ref.read_bytes() + b'\n')
    assert locate(revision) == weight
    with pytest.raises(LocalEntryNotFoundError):
        locate('main')
    before = weight.stat()
    ensure_main_ref(repo, revision)
    assert locate('main') == weight and weight.stat() == before
    fixed = ref.stat()
    ensure_main_ref(repo, revision)
    assert ref.stat().st_ino == fixed.st_ino and ref.stat().st_mtime_ns == fixed.st_mtime_ns


def test_conflicting_revision_is_preserved(tmp_path):
    revision = 'a' * 40
    (tmp_path/'snapshots'/revision).mkdir(parents=True)
    (tmp_path/'refs').mkdir()
    ref = tmp_path/'refs/main'
    ref.write_bytes(b'b' * 40)
    with pytest.raises(ValueError, match='Conflicting'):
        ensure_main_ref(tmp_path, revision)
    assert ref.read_bytes() == b'b' * 40
