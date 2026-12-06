"""Consolidate previous cache receipts; never read a beta payload again for this export."""
import csv
import hashlib
import io
import json
from pathlib import Path
from check_base import stamp
from integrate import HERE, SHARED, rows, install_text, sha

def main():
    table=io.StringIO()
    w=csv.writer(table,delimiter='\t',lineterminator='\n')
    w.writerow(['physical_path','s3_uri','bytes','etag','observed_sha256','prior_stimulus_sha256','mtime_ns','ctime_ns'])
    official=json.loads((SHARED/'stimuli/stimuli_sha256.json').read_text())
    count=0
    total=0
    for r in rows(HERE.parent/'laion_s3_audit_64e620dz/objects.tsv'):
        if r['local_status']!='same_size_unverified' or r['group'] not in ('GLM_primary','other_stimuli'):
            continue
        p=Path(r['local_path'])
        receipt=HERE/'base_hashes'/(hashlib.sha256(str(p).encode()).hexdigest()+'.json')
        data=json.loads(receipt.read_text())
        if data['stamp']!=stamp(p) or data['etag']!=r['s3_etag'] or data['path']!=str(p):
            raise ValueError(f'Stale base receipt: {p}')
        historic=official.get(p.name,'')
        if historic and data['sha256']!=historic:
            raise ValueError(p)
        w.writerow([p,r['s3_uri'],r['bytes'],r['s3_etag'],data['sha256'],historic,*data['stamp'][-2:]])
        count+=1; total+=int(r['bytes'])
    if count!=151 or sha(SHARED/'stimuli/task-images_metadata.csv')!=official['task-images_metadata.csv']:
        raise ValueError('Unexpected scope or stimulus order changed')
    install_text(HERE/'base-verified.tsv',table.getvalue())
    print(count,total,'bytes verified; both shared stimulus checksums matched')
if __name__=='__main__':
    main()
