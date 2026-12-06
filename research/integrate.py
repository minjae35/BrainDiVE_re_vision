"""Construct two file-level loader views. All writes stay in this workspace."""
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

from braindive_site import REPO, path

CODE = REPO / 'research'
HERE = path('workspace')
STUDY = path('study')
SHARED = path('shared')
SUP = path('supplement')
LOADER = path('loader')
ORIGINAL = path('original')
PROFILES = ('base-v1', 'research')
SUP_SHA = '7e2f815d169d3cf7970151737c660cf110831eb7f19614326b4c2d7b6347a7a3'
CATALOG_SHA = '06d48922a8702c99aa1006b17476dd058fa19382ad4e957c3ebb32700064d33b'
LOADER_TREE_SHA = 'fc1736a399d7b8356a59461fe54f6272bcb59dd8c39e54fc61b31b3007ded42a'
BASE_LEDGER_SHA = '3bbc9214c4280f326af16dc362e97531adddf7799f8ff1291fce8a1777fd622e'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter='\t'))

def install_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f'Unexpected link: {path}')
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f'Immutable record differs: {path}')
        return
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent) as out:
        out.write(content)
        out.flush()
        os.fsync(out.fileno())
        os.link(out.name, path)


def build():
    if (HERE/'catalog.tsv').exists():
        for profile in PROFILES:
            verify(profile)
        return
    from portable_data import build_views
    build_views()


def verify(profile):
    if (HERE/'data-receipt.json').exists() or not (HERE/'catalog.tsv').exists():
        from portable_data import verify_views
        verify_views(profile)
        verify_loader()
        return
    config = HERE/'config'/profile/'laion_fmri/config.json'
    if json.loads(config.read_text()).get('data_dir') != str(HERE/'views'/profile):
        raise ValueError(f'Loader data directory changed: {config}')
    if sha(HERE/'base-verified.tsv') != BASE_LEDGER_SHA:
        raise ValueError('Shared beta and stimulus verification ledger changed')
    if sha(HERE/'catalog.tsv')!=CATALOG_SHA or sha(CODE/'loader_tree.tsv')!=LOADER_TREE_SHA or sha(SUP/'manifest.tsv')!=SUP_SHA:
        raise ValueError('Pinned catalog, loader tree or supplement manifest changed')
    for r in rows(HERE/'catalog.tsv'):
        if r['profile']!=profile:
            continue
        p=HERE/'views'/profile/r['logical_path']
        st=p.stat()
        if p.readlink()!=Path(r['physical_path']) or p.resolve()!=Path(r['physical_path']) or (
            st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)!=tuple(int(r[k]) for k in ('inode','bytes','mtime_ns','ctime_ns')):
            raise ValueError(f'Input identity changed: {p}')
    verify_loader()


def verify_loader():
    if sha(CODE/'loader_tree.tsv') != LOADER_TREE_SHA:
        raise ValueError('Loader tree manifest changed')
    for line in (CODE/'loader_tree.tsv').read_text().splitlines():
        info,name=line.split('\t')
        payload=(LOADER/name).read_bytes()
        if hashlib.sha1(b'blob '+str(len(payload)).encode()+b'\0'+payload).hexdigest()!=info.split()[2]:
            raise ValueError(f'Loader or split changed: {name}')

if __name__=='__main__':
    import argparse
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['build','verify'])
    parser.add_argument('profile',choices=PROFILES,default='research',nargs='?')
    args=parser.parse_args()
    if args.action=='build':
        build()
    verify(args.profile)
