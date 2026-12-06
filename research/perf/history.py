"""Comparable reference records on the historical hardware for the 24 fixed fixtures."""
import json
from pathlib import Path
from statistics import median
from integrate import STUDY

def fixture(target,seed):
    folder=STUDY/'runs/table1_20750/gamma130/sub-01'/target/f'{seed:04d}'
    records=list(folder.glob('attempt-*/record.json'))
    if len(records)!=1:
        raise ValueError(f'Expected one complete attempt {folder}')
    r=json.loads(records[0].read_text())
    if (not r['passed'] or (r['seed'],r['target'],r['subject'],r['clip_guidance_scale'],r['steps'])
            !=(seed,target,'sub-01',130,50)):
        raise ValueError(folder)
    return r,records[0].with_name('image.png')

if __name__=='__main__':
    r=[fixture(target,seed)[0] for target in ['face','text'] for seed in range(12)]
    secs=[x['elapsed_sec'] for x in r]
    print(json.dumps(dict(n=len(r),sampling_sec_min=min(secs),sampling_sec_median=median(secs),
                         sampling_sec_max=max(secs),peak_allocated_mib_max=max(x['peak_vram_mib'] for x in r)),indent=2))
