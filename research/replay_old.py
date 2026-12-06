"""Run the archived numeric replay with its privately archived cluster table."""
import hashlib
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from integrate import STUDY

def main():
    archive=STUDY/'cache/final-report-history.MYNYy8RD'
    src=STUDY/'references/readiness/replay.py'
    missing='references/final_report/results/cluster.csv'
    expected=dict((line.split(None,1)[1].strip().lstrip('./'),line.split()[0])
                  for line in (archive/'report.before.sha256').read_text().splitlines())
    with tarfile.open(archive/'private-report.tar','r') as tar:
        cluster=tar.extractfile(missing).read()
    if hashlib.sha256(cluster).hexdigest()!=expected[missing]:
        raise ValueError('Private replay table identity mismatch')
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        private=root/missing
        private.parent.mkdir(parents=True)
        private.write_bytes(cluster)
        script=root/'references/readiness/replay.py'
        script.parent.mkdir()
        script.write_bytes(src.read_bytes())
        for rel in re.findall(r'(?:DATA|REF) / "([^"]+)"',src.read_text()):
            dest=(script.parent/'data'/rel if '/' not in rel else root/'references'/rel)
            if dest.is_file():
                continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.symlink_to(STUDY/dest.relative_to(root))
        subprocess.run([sys.executable,'-B',str(script)],check=True)
if __name__=='__main__':
    main()
