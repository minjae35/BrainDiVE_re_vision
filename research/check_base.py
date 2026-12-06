"""First content verification of shared objects previously checked only by length."""
import csv
import hashlib
import json
from pathlib import Path

from integrate import HERE
INVENTORY = HERE.parent / 'laion_s3_audit_64e620dz/objects.tsv'

def stamp(path):
    st = path.stat()
    return [st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]

def main():
    with INVENTORY.open() as f:
        rows = [r for r in csv.DictReader(f, delimiter='\t') if r['local_status'] == 'same_size_unverified'
                and r['group'] in ('GLM_primary', 'other_stimuli')]
    cache = HERE / 'base_hashes'
    cache.mkdir(exist_ok=True)
    for r in rows:
        p = Path(r['local_path'])
        out = cache / (hashlib.sha256(str(p).encode()).hexdigest()+'.json')
        before = stamp(p)
        if out.exists():
            old = json.loads(out.read_text())
            if old['stamp'] == before and old['etag'] == r['s3_etag'] and old['path'] == str(p):
                continue
        sha = hashlib.sha256()
        parts = []
        single = hashlib.md5() if '-' not in r['s3_etag'] else None
        with p.open('rb') as f:
            while block := f.read(8*1024**2):
                sha.update(block)
                if single is None:
                    parts.append(hashlib.md5(block).digest())
                else:
                    single.update(block)
        etag = hashlib.md5(b''.join(parts)).hexdigest()+'-'+str(len(parts)) if '-' in r['s3_etag'] else single.hexdigest()
        if before != stamp(p) or before[1] != int(r['bytes']) or etag != r['s3_etag']:
            raise ValueError(f'Changed shared object or multipart ETag mismatch: {p}')
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(path=str(p),stamp=before,etag=etag,sha256=sha.hexdigest())))
        tmp.replace(out)
    print(f'All {len(rows)} base identities verified')
if __name__=='__main__':
    main()
