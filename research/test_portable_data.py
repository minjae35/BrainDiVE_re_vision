import hashlib
import io

import pytest
import portable_data as data


@pytest.fixture(autouse=True)
def private_test_root(tmp_path, monkeypatch):
    # The managed runner maps the host root UID to nobody. Exercise the real
    # checks from pytest's private directory and never trust that mapping in production.
    check = data.private_dir
    monkeypatch.setattr(data, "private_dir", lambda p: check(p, anchor=tmp_path))


def test_group_writable_parent_is_rejected(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o700)
    shared.chmod(0o770)
    with pytest.raises(ValueError, match="Unsafe directory"):
        data.private_dir(shared/"child")
    assert not (shared/"child").exists()


def record(blob):
    return dict(s3_uri='s3://laion-fmri/example', etag='e'*32, bytes=str(len(blob)),
                sha256=hashlib.sha256(blob).hexdigest())


def test_resumes_only_pinned_tail(tmp_path):
    blob = b'abcdefg'
    row = record(blob)
    target = tmp_path/'example'
    tmp_path.chmod(0o700)
    partial = tmp_path/'.example.partial'
    partial.write_bytes(blob[:3])
    partial.chmod(0o600)

    def open_tail(req, timeout):
        assert req.get_header('If-match') == '"' + row['etag'] + '"'
        assert req.get_header('Range') == 'bytes=3-'
        r = io.BytesIO(blob[3:])
        r.geturl = lambda: req.full_url
        r.status = 206
        r.headers = {'ETag': req.get_header('If-match'), 'Content-Length': '4',
                     'Content-Range': 'bytes 3-6/7'}
        return r

    data.restore(row, target, open_tail)
    assert target.read_bytes() == blob and not partial.exists()
    data.restore(row, target, lambda *_: pytest.fail('Repeated GET'))
    target.write_bytes(b'changed')
    with pytest.raises(ValueError, match='identity'):
        data.restore(row, target)
    assert target.read_bytes() == b'changed'


def test_reject_alias_and_escape(tmp_path):
    target = tmp_path/'target'
    target.write_bytes(b'x')
    alias = tmp_path/'alias'
    alias.symlink_to(target)
    with pytest.raises(ValueError, match='link'):
        data.restore(record(b'x'), alias)
    for key in ('../foo', '/bad', 'a/../b'):
        with pytest.raises(ValueError):
            data.relative(key)


def test_views_use_local_stamps_and_detect_replacement(tmp_path, monkeypatch):
    import integrate
    roots = {k: tmp_path/k for k in ('shared','supplement','workspace')}
    roots['shared'].mkdir()
    p = roots['shared']/'original'
    p.write_bytes(b'pinned')
    row = dict(record(b'pinned'), storage='shared', relative_path='original', logical_path='renamed')
    monkeypatch.setattr(data, 'records', lambda: [dict(row, profile=k) for k in data.PROFILES])
    monkeypatch.setattr(data, 'path', roots.__getitem__)
    monkeypatch.setattr(integrate, 'verify_loader', lambda: None)
    data.build_views()
    for profile in data.PROFILES:
        data.verify_views(profile)
        assert (roots['workspace']/'views'/profile/'renamed').readlink() == p
    backup = p.with_name('backup')
    p.rename(backup)
    p.write_bytes(backup.read_bytes())
    with pytest.raises(ValueError, match='Input changed'):
        data.verify_views('research')
