"""Index the physical shared archive without exposing superseded files to the active loader."""
import csv
import io
import json
from collections import defaultdict
from integrate import SHARED,HERE,rows,install_text

def main():
    records=defaultdict(list)
    for row in rows(HERE.parent/'laion_s3_audit_64e620dz/objects.tsv'):
        if row['local_path']:
            records[row['local_path']].append(row)
    active={r['physical_path'] for r in rows(HERE/'catalog.tsv') if r['profile']=='research'}
    stream=io.StringIO()
    writer=csv.writer(stream,delimiter='\t',lineterminator='\n')
    writer.writerow(['shared_relative_path','bytes','inode','mtime_ns','research_view','inventory_candidates'])
    count=0
    for p in sorted(SHARED.rglob('*')):
        if not p.is_file():
            continue
        stat=p.stat()
        info=[dict(uri=r['s3_uri'],status=r['local_status'],etag=r['s3_etag']) for r in records[str(p)]]
        writer.writerow([p.relative_to(SHARED),stat.st_size,stat.st_ino,stat.st_mtime_ns,int(str(p) in active),
                         json.dumps(info,separators=(',',':'))])
        count+=1
    install_text(HERE/'shared-archive.tsv',stream.getvalue())
    print(count,'physical files')
if __name__=='__main__':
    main()
