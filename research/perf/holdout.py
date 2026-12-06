"""A separate evaluation entry point for a completed, immutable full-fLoc fit."""
import argparse
import json
import os
import tempfile
from pathlib import Path
import laion_fmri
import numpy as np
import torch
from independent_inputs import OUT, context, session_input, file_sha
from full_floc import check_encoder
from laion_pipeline.dataset import build_higher_readout,clip_normalize
from laion_pipeline.train import embedding_of,make_backbone
from laion_pipeline.preprocess import STD_EPS

def add_holdout(ids,raw,lookup,mean,std,support,sums,counts,reps):
    rows=np.array([i for i,name in enumerate(ids) if name in lookup],dtype=int)
    if not len(rows): return
    x=raw[rows]
    good=np.isfinite(x)&support
    dest=np.array([lookup[ids[i]] for i in rows])
    np.add.at(sums,dest,np.where(good,(x-mean)/(std+STD_EPS),0))
    np.add.at(counts,dest,good)
    np.add.at(reps,dest,1)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('subject')
    ap.add_argument('split')
    a=ap.parse_args()
    sub,rec,axis,(_,test)=context(a.subject,a.split)
    folder=OUT/'models'/a.subject/a.split
    receipt=json.loads((folder/'receipt.json').read_text())
    if receipt['split']!=rec or receipt['epochs']!=100 or receipt['encoder_sha256']!=check_encoder() or (
        file_sha(OUT/'guides'/(a.subject+'.json'))!=receipt['guide_columns_sha256']):
        raise ValueError('Model does not match registered experiment')
    for name in ('00100.chkpt','normalizers.npz'):
        if file_sha(folder/name)!=receipt['files'][name]: raise ValueError(name)
    names=sorted(test)
    lookup={n:i for i,n in enumerate(names)}
    sums=np.zeros((len(names),len(axis)),np.float64)
    counts=np.zeros(sums.shape,np.int32)
    reps=np.zeros(len(names),np.int32)
    with np.load(folder/'normalizers.npz') as stats:
        sessions=stats['sessions'].tolist()
        if sessions!=list(sub.get_sessions()) or sessions!=[s for s,_ in receipt['session_inputs']]:
            raise ValueError('Normalizer session order differs')
        mean,std,valid=(stats[k] for k in ('mean','std','support'))
        for j,s in enumerate(sessions):
            ids,raw,h=session_input(sub,s,axis,rec)
            if h!=receipt['session_inputs'][j][1]: raise ValueError('Session input changed')
            add_holdout(ids,raw,lookup,mean[j],std[j],valid[j],sums,counts,reps)
    expected=sub.metadata.image_name.value_counts().reindex(names,fill_value=0).to_numpy()
    if not np.array_equal(reps,expected) or min(reps)==0: raise ValueError('Holdout repeat counts differ')
    observed=np.divide(sums,counts,out=np.full_like(sums,np.nan),where=counts>0).astype('float32')
    if not os.getenv('SLURM_JOB_ID') or torch.cuda.device_count()!=1: raise ValueError('Single allocated GPU required')
    device=torch.device('cuda:0')
    backbone=make_backbone(device)
    head=build_higher_readout(len(axis)).to(device).eval()
    head.load_state_dict(torch.load(folder/'00100.chkpt',weights_only=True,map_location=device)['network'],strict=True)
    predicted=[]
    with laion_fmri.load_stimuli() as stim, torch.no_grad():
        for start in range(0,len(names),64):
            x=np.stack([clip_normalize(np.asarray(stim.images.get(n,as_displayed=True))) for n in names[start:start+64]])
            with torch.autocast('cuda'):
                z=embedding_of(backbone,torch.from_numpy(x).to(device))
            predicted.append(head.forward_higher(z,z,z,['1']).float().cpu().numpy())
    pred=np.concatenate(predicted)
    if pred.shape!=observed.shape or not np.isfinite(pred).all(): raise ValueError('Invalid predictions')
    parent=OUT/'evaluations'/a.subject
    parent.mkdir(parents=True,exist_ok=True)
    dst=parent/(a.split+'.npz')
    with tempfile.NamedTemporaryFile(dir=parent) as f:
        np.savez(f,prediction=pred,observed=observed,valid_count=counts,repeats=reps,image_name=np.asarray(names),
                 model_receipt=file_sha(folder/'receipt.json'),axis_sha256=rec['full_floc_indices_sha256'])
        f.flush()
        os.link(f.name,dst)
if __name__=='__main__':
    os.umask(0o077)
    main()
