"""Short paired-generation check for an epoch-100 independent-axis guide, run after its fit."""
import argparse
import json
import os
import tempfile
from pathlib import Path
import numpy as np
import torch
from batch_search import modes_at
from benchmark import preflight, sample_serial
from full_floc_targets import target_columns
from independent_inputs import OUT, context, file_sha
from laion_pipeline.dataset import build_higher_readout
from laion_pipeline.guidance import load_original_pipeline_class, load_pipe
from laion_pipeline.train import make_backbone
from optimize import generate_batch

def rgb8(x):
    return np.clip(np.round(x*255),0,255).astype('uint8')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('subject')
    ap.add_argument('split')
    ap.add_argument('benchmark_run',type=Path,help='Completed A40 benchmark directory containing summary.json')
    args=ap.parse_args()
    if not os.getenv('SLURM_JOB_ID') or torch.cuda.device_count()!=1 or torch.cuda.get_device_name().split()[-1]!='A40':
        raise ValueError('Allocate one A40 for the trained-guide check')
    os.umask(0o077)
    run=args.benchmark_run.resolve()
    summary=json.loads((run/'summary.json').read_text())
    env=preflight()
    if json.loads((run/'environment.json').read_text())!=env:
        raise ValueError('Benchmark runtime, code or inputs differ from current environment')
    mode=summary['fixture_winner']
    width=modes_at(32)[mode]
    _,rec,axis,_=context(args.subject,args.split)
    model=OUT/'models'/args.subject/args.split
    receipt=json.loads((model/'receipt.json').read_text())
    targets=target_columns(args.subject)
    guide=OUT/'guides'/(args.subject+'.json')
    if (receipt['epochs']!=100 or receipt['split']!=rec or targets!=json.loads(guide.read_text())
        or receipt['guide_columns_sha256']!=file_sha(guide) or targets['axis_sha256']!=rec['full_floc_indices_sha256']
        or file_sha(model/'00100.chkpt')!=receipt['files']['00100.chkpt']):
        raise ValueError('Model or guide identity mismatch')
    device=torch.device('cuda:0')
    head=build_higher_readout(len(axis)).to(device).eval()
    head.load_state_dict(torch.load(model/'00100.chkpt',weights_only=True,map_location=device)['network'],strict=True)
    backbone=make_backbone(device)
    pipe=load_pipe(load_original_pipeline_class(),device)
    seeds=list(range(max(2,width)))
    rows=[]
    for roi,columns in targets['columns'].items():
        idx=torch.tensor(columns,device=device)
        for start in range(0,len(seeds),width):
            part=seeds[start:start+width]
            samples=[sample_serial(pipe,backbone,head,idx,[s],device) for s in part]
            ref=np.concatenate([rgb8(x) for x,_ in samples])
            traces=np.concatenate([t for _,t in samples])
            if mode=='serial':
                images,observed=ref,traces
            else:
                candidate,observed=generate_batch(pipe,backbone,head,idx,part,device,mode=='bf16guide2')
                images=rgb8(candidate)
            for s,base,new,a,b in zip(part,ref,images,traces,observed,strict=True):
                delta=int(np.abs(base.astype('int16')-new.astype('int16')).max())
                rows.append(dict(roi=roi,seed=s,pixel_max=delta,trace_max_abs=float(np.abs(a-b).max()),
                                 passed=bool(delta==0 and np.allclose(a,b,atol=1e-5,rtol=1e-4))))
    result=dict(subject=args.subject,split=args.split,mode=mode,model_receipt=file_sha(model/'receipt.json'),
                summary_sha256=file_sha(run/'summary.json'),serial_history_equivalent=summary['serial_history_equivalent'],
                paired_candidate=mode!='serial',guide_traces_passed=all(r['passed'] for r in rows),observations=rows)
    parent=OUT/'guide-checks'/args.subject/args.split
    parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=parent,prefix='check-',suffix='.json',delete=False) as out:
        json.dump(result,out,allow_nan=False,indent=2)
        print(out.name)
    if not result['guide_traces_passed']: raise SystemExit('Candidate differs on the independent guide')
if __name__=='__main__': main()
