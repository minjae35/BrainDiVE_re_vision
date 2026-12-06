"""Recreate the small historical review fixture in private storage; no beta or model copies."""
import hashlib
import os
import tarfile
import subprocess
from braindive_site import REPO
from pathlib import Path
from integrate import HERE, STUDY

def main():
    os.umask(0o077)
    fixture=HERE/'test-fixtures'
    revision = "a9f208d1a664406759ee636de6da09400d27b45b"
    tracked = set(subprocess.check_output(
        ["git", "ls-tree", "-rz", "--name-only", revision], cwd=REPO
    ).decode().rstrip("\0").split("\0"))
    def archived(name):
        return subprocess.check_output(["git", "show", revision + ":" + name], cwd=REPO)

    archive=STUDY/'cache/final-report-history.MYNYy8RD'
    sums={name:digest for digest,name in (r.split(None,1) for r in (archive/'report.before.sha256').read_text().splitlines())}
    names=set(archived('references/readiness/files.txt').decode().splitlines())
    for group in ('generalization/roi','opa_methods','opa_robustness','opa_retinotopy','opa_threshold','generation_audit','submission_audit'):
        names.update(str(p.relative_to(STUDY)) for p in (STUDY/'references'/group).rglob('*') if p.is_file())
    with tarfile.open(archive/'private-report.tar') as tar:
        names.update(sums)
        for name in sorted(names):
            if Path(name).is_absolute() or '..' in Path(name).parts:
                raise ValueError(name)
            if name in sums:
                data=tar.extractfile(name).read()
                if hashlib.sha256(data).hexdigest()!=sums[name]:
                    raise ValueError(name)
            elif name in tracked:
                data=archived(name)
            else:
                data=(STUDY/name).read_bytes()
            out=fixture/name
            out.parent.mkdir(parents=True,exist_ok=True)
            if out.exists():
                if out.read_bytes()!=data:
                    raise ValueError(out)
            else:
                with out.open('xb') as f: f.write(data)
    for directory in (HERE/'outputs/research/legacy-method',):
        directory.mkdir(parents=True, exist_ok=True)
        dest=directory/'references'
        if not dest.exists():
            dest.symlink_to(fixture/'references')
        if dest.resolve()!=fixture/'references':
            raise ValueError(dest)
    print(f'{len(names)} private review fixture files, {len(sums)} archived SHA-256s verified')
if __name__=='__main__':
    main()
