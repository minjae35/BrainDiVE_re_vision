"""Frozen full-fLoc axis, common trial cache, and FIT-only targets for the published TYPE D estimand."""
from integrate import CODE
import csv
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path
import h5py
import laion_fmri
import nibabel as nib
import numpy as np
import pandas as pd
from laion_fmri._paths import betas_path
from laion_fmri.splits import get_train_test_ids
from laion_pipeline.indexing import volume_index
from laion_pipeline.preprocess import replication_image_sets, STD_EPS
from independent_grid import on_grid
from freeze_axes import list_digest
from integrate import HERE, sha, verify

BASE=HERE/'views/research'
OUT=HERE/'outputs/full-floc-v1'
AXIS_TABLE=CODE/'splits-and-axes.tsv'
TABLE_HASH='59d51ca064fa1d9a8297a2ed5d292aa223f442883c9039ae50ae9af42e19da63'

def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f,delimiter='\t'))

def context(subject, split):
    verify('research')
    if Path(laion_fmri.get_data_dir())!=BASE or sha(AXIS_TABLE)!=TABLE_HASH:
        raise ValueError('Wrong loader root or split ledger')
    rec=next(r for r in rows(AXIS_TABLE) if (r['subject'],r['split'])==(subject,split))
    axis_path=HERE/'axes'/f'{subject}_full_floc.npy'
    if sha(axis_path)!=rec['full_floc_indices_sha256']:
        raise ValueError('Independent axis identity mismatch')
    if split=='replication':
        ids=tuple(map(sorted,replication_image_sets(pd.read_csv(BASE/'stimuli/task-images_metadata.csv'),subject)))
    else:
        ids=get_train_test_ids(split,subject)
    for names,kind in zip(ids,('train','test'),strict=True):
        if list_digest(names)!=rec[kind+'_ids_sha256'] or len(set(names))!=len(names):
            raise ValueError(f'Split identity changed: {kind}')
    if set(ids[0]) & set(ids[1]):
        raise ValueError('Image IDs cross fitting boundary')
    return laion_fmri.load_subject(subject), rec, np.load(axis_path), ids

def file_sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def session_input(sub,ses,axis,rec):
    sid=sub.subject_id
    ref=nib.load(betas_path(BASE,sid,ses))
    if hashlib.sha256(ref.affine.astype('<f8').tobytes()).hexdigest()!=rec['grid_affine_sha256']:
        raise ValueError(f'Changed beta affine {sid} {ses}')
    table=sub.get_trial_info(ses).reset_index(drop=True)
    names=table.label.astype(str).to_numpy()
    meta=sub.metadata[sub.metadata.session==ses]
    np.testing.assert_array_equal(volume_index(table), meta.session_trial.to_numpy())
    np.testing.assert_array_equal(names,meta.image_name.to_numpy())
    if len(names)!=ref.shape[-1]:
        raise ValueError('Trial count changed')
    directory=Path(betas_path(BASE,sid,ses)).parent
    def unique(pattern):
        p,=directory.glob(pattern)
        return p
    model,r2,hrf=map(unique,('*model.h5','*desc-R2_statmap.nii.gz','*HRFindex_dseg.nii.gz'))
    identity=dict(subject=sid,session=ses,axis=rec['full_floc_indices_sha256'],catalog=rec['catalog_sha256'],
                  row_ids=list_digest(names),shape=[len(names),len(axis)],format=1,
                  model=str(model.resolve()),r2=str(r2.resolve()),hrf=str(hrf.resolve()))
    parent=OUT/'sessions'/sid
    parent.mkdir(parents=True,exist_ok=True)
    dest=parent/ses
    with (parent/(ses+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not dest.exists():
            # R2 and HRF identify released HDF rows only. Neither determines the output axis.
            stats=np.asarray(on_grid(ref,r2).dataobj).ravel()
            hrfindex=np.asarray(on_grid(ref,hrf).dataobj).ravel()
            vox=np.flatnonzero((stats!=0)|(hrfindex!=0))
            at=np.searchsorted(vox,axis)
            present=np.flatnonzero(np.isin(axis,vox))
            positions=at[present]
            raw=np.full((len(names),len(axis)),np.nan,dtype='<f4')
            with h5py.File(model,'r') as h:
                np.testing.assert_array_equal(stats[vox],h['R2'][:,0,0])
                np.testing.assert_array_equal(hrfindex[vox],h['HRFindex'][:,0,0])
                d=h['betasmd']
                if d.shape!=(len(vox),1,1,len(names)):
                    raise ValueError('HDF row/trial shape mismatch')
                for group in np.split(np.arange(len(positions)),np.flatnonzero(np.diff(positions)>64)+1):
                    if group.size:
                        rr=positions[group]
                        raw[:,present[group]]=d[rr[0]:rr[-1]+1,0,0,:][rr-rr[0]].T
            with tempfile.TemporaryDirectory(dir=parent) as temp:
                pack=Path(temp)/'ready'
                pack.mkdir()
                np.save(pack/'trials.npy',raw,allow_pickle=False)
                (pack/'receipt.json').write_text(json.dumps(dict(identity=identity,sha256=file_sha(pack/'trials.npy'))))
                pack.rename(dest)
        receipt=json.loads((dest/'receipt.json').read_text())
        if receipt['identity']!=identity or file_sha(dest/'trials.npy')!=receipt['sha256']:
            raise ValueError(f'Cached session changed: {dest}')
    return names,np.load(dest/'trials.npy',mmap_mode='r'),receipt['sha256']

def fit_statistics(x):
    finite=np.isfinite(x)
    count=finite.sum(axis=0)
    clean=np.where(finite,x,0).astype(np.float64)
    mean=clean.sum(axis=0)/np.maximum(count,1)
    d=np.where(finite,clean-mean,0)
    std=np.sqrt((d*d).sum(axis=0)/np.maximum(count,1))
    return mean,std,(count>=2)&(std>STD_EPS)

def add_fit(ids,raw,lookup,sums,counts,repeats):
    idx=np.array([i for i,n in enumerate(ids) if n in lookup],dtype=int)
    if len(idx)<2:
        raise ValueError('Fewer than two FIT rows in session')
    x=raw[idx]
    mean,std,valid=fit_statistics(x)
    target=np.array([lookup[ids[i]] for i in idx])
    good=np.isfinite(x)&valid
    normalized=np.where(good,(x-mean)/(std+STD_EPS),0)
    np.add.at(sums,target,normalized)
    np.add.at(counts,target,good)
    np.add.at(repeats,target,1)
    return mean,std,valid

def fit_data(subject,split,sessions=None,setup=None):
    sub,rec,axis,(train,unused_test)=setup or context(subject,split)
    names=np.asarray(sorted(train),dtype=str)
    lookup={name:i for i,name in enumerate(names)}
    sums=np.zeros((len(names),len(axis)),np.float64)
    counts=np.zeros(sums.shape,np.int32)
    repeats=np.zeros(len(names),np.int32)
    stats=[]
    sources=[]
    for ses in (sessions or sub.get_sessions()):
        ids,raw,digest=session_input(sub,ses,axis,rec)
        stats.append(add_fit(ids,raw,lookup,sums,counts,repeats))
        sources.append((ses,digest))
    if sessions is None:
        expected=sub.metadata.image_name.value_counts().reindex(names,fill_value=0).to_numpy()
        if (repeats==0).any() or not np.array_equal(repeats,expected):
            raise ValueError('Training repeat counts disagree with participant metadata')
    used=repeats>0
    mask=counts[used]>0
    if not mask.any(axis=1).all():
        raise ValueError('Training image has no usable measurements')
    if sessions is None and not mask.any(axis=0).all():
        raise ValueError('A full-fLoc output is never observed in FIT; review coverage before fitting')
    values=(sums[used]/np.maximum(counts[used],1)).astype(np.float32)
    return names[used],values,mask,stats,sources,rec
