"""Restore pinned objects on a private Linux filesystem and construct loader views."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import stat
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from braindive_site import REPO, path, settings

LOCK = REPO / 'config/dataset-lock.tsv'
LOCK_SHA = '6e01b26fb7d1960375351acb7b1d08f4f843d9304389d9e11bd1264c0e75325e'
PROFILES = ('base-v1', 'research')


def digest(filename):
    with filename.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def relative(value):
    name = Path(value)
    if name.is_absolute() or not name.parts or '..' in name.parts or str(name) != value:
        raise ValueError(f'Invalid relative path {value!r}')
    return name


def records():
    if digest(LOCK) != LOCK_SHA:
        raise ValueError('Dataset content lock changed')
    with LOCK.open() as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    seen = set()
    for r in rows:
        key = (r['profile'], relative(r['logical_path']))
        relative(r['relative_path'])
        if (r['profile'] not in PROFILES or r['storage'] not in ('shared', 'supplement')
                or not re.fullmatch('[0-9a-f]{64}', r['sha256']) or key in seen):
            raise ValueError(f'Invalid lock record {key}')
        seen.add(key)
    return rows


def stamp(p):
    s = p.lstat()
    if p.resolve() != p or not stat.S_ISREG(s.st_mode):
        raise ValueError(f'Unexpected file type or link {p}')
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def check_file(p, row):
    before = stamp(p)
    if before[2] != int(row['bytes']) or digest(p) != row['sha256'] or stamp(p) != before:
        raise ValueError(f'File identity differs from registered content {p}')
    return before


def private_dir(p, anchor=Path("/")):
    # The first private ancestor protects all children. Reject writable ancestors
    # where another account could replace the private directory itself.
    p.relative_to(anchor)
    for parent in (*reversed(p.parents), p):
        if not parent.is_relative_to(anchor):
            continue
        if not parent.exists():
            parent.mkdir(mode=0o700)
        s = parent.lstat()
        if not stat.S_ISDIR(s.st_mode) or s.st_uid not in (0, os.getuid()) or (
                s.st_mode & 0o022 and not (s.st_uid == 0 and s.st_mode & stat.S_ISVTX)):
            raise ValueError(f'Unsafe directory for private restoration {parent}')
    if p.stat().st_uid != os.getuid() or p.stat().st_mode & 0o077:
        raise ValueError(f'Private output directory required {p}')


def restore(row, target, opener=urlopen):
    if target.exists() or target.is_symlink():
        check_file(target, row)
        return
    uri, etag = row['s3_uri'], row['etag']
    if not uri.startswith('s3://laion-fmri/') or not etag:
        raise ValueError(f'Provision matching archived bytes at {target} (SHA-256 {row["sha256"]})')
    private_dir(target.parent)
    partial = target.with_name('.' + target.name + '.partial')
    fd = os.open(partial, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, 'r+b') as out:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if target.exists():
            check_file(target, row)
            return
        s = os.fstat(fd)
        if not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077 or s.st_nlink != 1:
            raise ValueError(f'Unsafe partial {partial}')
        size = int(row['bytes'])
        start = out.seek(0, os.SEEK_END)
        if start > size:
            raise ValueError(f'Oversized partial {partial}')
        if start < size:
            url = 'https://laion-fmri.s3.us-west-2.amazonaws.com/' + quote(uri.split('/', 3)[3], safe='/')
            headers = {'If-Match': '"' + etag + '"', 'Accept-Encoding': 'identity'}
            if start:
                headers['Range'] = f'bytes={start}-'
            with opener(Request(url, headers=headers), timeout=60) as response:
                if (response.geturl() != url or response.status != (206 if start else 200)
                        or response.headers.get('ETag') != headers['If-Match']
                        or int(response.headers.get('Content-Length', -1)) != size - start
                        or start and response.headers.get('Content-Range') != f'bytes {start}-{size-1}/{size}'):
                    raise ValueError(f'Unexpected S3 response for {uri}')
                for block in iter(lambda: response.read(1024 * 1024), b''):
                    out.write(block)
            out.flush()
            os.fsync(fd)
        check_file(partial, row)
        os.link(partial, target)
        partial.unlink()


def source(r):
    return path(r['storage']) / relative(r['relative_path'])


def build_views():
    from integrate import install_text, verify_loader
    verify_loader()
    runtime = path('workspace')
    private_dir(runtime)
    stamps = {}
    for row in records():
        p = source(row)
        if str(p) not in stamps:
            stamps[str(p)] = check_file(p, row)
        dest = runtime / 'views' / row['profile'] / relative(row['logical_path'])
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.parent.resolve() != dest.parent:
            raise ValueError(f'Unexpected view directory {dest.parent}')
        if not dest.is_symlink():
            dest.symlink_to(p)
        if dest.resolve(strict=True) != p:
            raise ValueError(f'View collision {dest}')
    for profile in PROFILES:
        config = runtime/'config'/profile/'laion_fmri/config.json'
        install_text(config, json.dumps({'data_dir': str(runtime/'views'/profile)})+'\n')
    install_text(runtime/'data-receipt.json', json.dumps({'lock': LOCK_SHA, 'files': stamps}, sort_keys=True)+'\n')


def verify_views(profile):
    runtime = path('workspace')
    receipt = json.loads((runtime/'data-receipt.json').read_text())
    root = runtime/'views'/profile
    cfg = runtime/'config'/profile/'laion_fmri/config.json'
    if receipt['lock'] != LOCK_SHA or json.loads(cfg.read_text()).get('data_dir') != str(root):
        raise ValueError('Receipt or loader configuration differs')
    for row in records():
        if row['profile'] == profile:
            p = source(row)
            link = root/row['logical_path']
            if (link.readlink() != p or link.resolve(strict=True) != p
                    or receipt['files'][str(p)] != stamp(p)):
                raise ValueError(f'Input changed {p}')


def fetch():
    if 'nfs' in settings:
        raise ValueError('Use the NFS downloader on Axon. Private restore requires private storage.')
    rows = records()
    # Fail before any transfers if the local-only historical inputs are missing.
    for row in rows:
        if not row['s3_uri']:
            check_file(source(row), row)
    done = set()
    for row in rows:
        p = source(row)
        if p not in done:
            restore(row, p)
            done.add(p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['fetch', 'build'])
    os.umask(0o077)
    if parser.parse_args().action == 'fetch':
        fetch()
    else:
        build_views()
