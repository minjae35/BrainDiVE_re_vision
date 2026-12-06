"""Audit the Axon path from trial tables to actual study inputs without fitting or scoring."""
import json
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import torch
import h5py
import laion_fmri
from laion_fmri._paths import betas_path
from laion_fmri.splits import get_train_test_ids
from laion_pipeline.dataset import HigherVisualDataset
from laion_pipeline.indexing import assert_session_index
from laion_pipeline.masks import higher_visual_mask
from laion_pipeline.preprocess import ReplicationArrays, replication_image_sets
from integrate import HERE, LOADER, STUDY, verify
from independent_grid import independent_mask, beta_block

def check(condition,message):
    if not condition:
        raise ValueError(message)

def first_beta(path):
    with zipfile.ZipFile(path) as archive, archive.open('train_beta.npy') as f:
        if np.lib.format.read_magic(f)!=(1,0):
            raise ValueError('Unexpected cache format')
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        check(not fortran and len(shape)==2,'Cache axis')
        return np.frombuffer(f.read(shape[1]*dtype.itemsize),dtype=dtype).copy()

def main():
    profile=os.getenv('BRAINDIVE_PROFILE','research')
    verify(profile)
    root=HERE/'views'/profile
    check(Path(laion_fmri.get_data_dir())==root and Path(laion_fmri.__file__).parent==LOADER/'laion_fmri','Wrong loader or data root')
    out=dict(profile=profile,executable=sys.executable,loader=laion_fmri.__version__,python=sys.version.split()[0],torch=torch.__version__,nibabel=nib.__version__,pandas=pd.__version__,
             numpy=np.__version__,cuda_build=torch.version.cuda,participants={},embeddings={})
    catalog=pd.read_csv(root/'stimuli/task-images_metadata.csv')
    ids=catalog.image_name
    check(len(ids)==25052 and ids.is_unique,'Catalog')
    with laion_fmri.load_embeddings('all') as emb:
        for model in emb.models:
            with h5py.File(root/'stimuli'/f'task-images_desc-{model}_embeddings.h5') as h:
                np.testing.assert_array_equal(ids,h['image_ids'].asstr()[:])
                check(np.all(h['valid'][:]),model)
                np.testing.assert_array_equal(emb.get(model,ids.iloc[0]),h['embedding'][0])
                out['embeddings'][model]=list(h['embedding'].shape)
    if profile=='research':
        labels=pd.read_csv(root/'stimuli/task-images_desc-labels.csv')
        dictionary=pd.read_csv(root/'stimuli/task-images_desc-labeldictionary.csv')
        check(not labels.duplicated(['image_name','label_idx']).any() and labels.image_name.isin(ids).all(),'Label keys')
        check(dictionary.label.is_unique and labels.label.isin(dictionary.label).all(),'Dictionary join')
        covered=set(labels.image_name)
        out['labels']=dict(rows=len(labels),images=len(covered),dictionary=len(dictionary),sources=labels.source.value_counts().to_dict(),
                           coverage_by_dataset={str(k):[int(g.image_name.isin(covered).sum()),len(g)] for k,g in catalog.groupby('dataset')})
    subjects=['sub-01','sub-03','sub-05','sub-06','sub-07']
    check(laion_fmri.get_subjects()==subjects,'Participant list')
    coverage=pd.read_csv(STUDY/'references/voxel_selection_audit/coverage.csv')
    with laion_fmri.load_stimuli() as stimuli:
        for s in subjects:
            subject=laion_fmri.load_subject(s)
            t=subject.metadata
            np.testing.assert_array_equal(ids.to_numpy()[t.stim_idx.to_numpy(int)],t.image_name)
            sessions=subject.get_sessions()
            check(list(sessions)==[f'ses-{i:02}' for i in range(1,31)],s)
            for session in sessions:
                assert_session_index(subject,session)
            image=nib.load(betas_path(root,s,sessions[0]))
            ind=independent_mask(root,s,image)
            brain=subject.get_brain_mask(source='rsquare')
            axis=higher_visual_mask(subject)
            support=np.zeros(brain.shape,dtype=bool).reshape(image.shape[:3])
            support[brain.reshape(image.shape[:3])]=axis
            row=coverage[(coverage.subject==s)&(coverage.roi=='fLoc_union')].iloc[0]
            check(ind.sum()==row.full and (ind&support).sum()==row.in_checkpoint,'Independent grid '+s)
            resp=beta_block(image,ind,0,2)
            check(resp.shape==(2,int(ind.sum())) and np.isfinite(resp).any(),'Real beta block '+s)
            split_names=['replication','tau','ood',*(f'{f}_{i}' for f in ('random','cluster_k5') for i in range(5))]
            for split in split_names:
                if split=='replication':
                    train,test=replication_image_sets(catalog,s)
                    cache=STUDY/'cache'/f'{s}_replication_higher.npz'
                    run=STUDY/'runs'/s/'full100'
                else:
                    train,test=get_train_test_ids(split,s)
                    cache=STUDY/'cache'/f'{s}_generalization_{split}.npz'
                    run=STUDY/'runs'/s/'generalization'/split
                with np.load(cache) as z:
                    for expected,key in [(train,'train_image'),(test,'test_image')]:
                        names=z[key]
                        check(len(expected)==len(names)==len(set(expected)) and set(names)==set(expected),f'{s}/{split}/{key}')
                    check(not set(train)&set(test),f'{s}/{split}/overlap')
                    if split=='replication':
                        names=z['train_image'][:1]; beta=first_beta(cache)[None,:]
                        arrays=ReplicationArrays(s,tuple(sessions),names,beta,z['train_reps'][:1],names[:0],beta[:0],np.array([]),beta.shape[1])
                        example=HigherVisualDataset(arrays,'train',stimuli=stimuli)[0]
                        check(example['image'].shape==(3,224,224) and torch.isfinite(example['image']).all(),'Image batch')
                weights=torch.load(run/'real/00100.chkpt',map_location='meta',weights_only=True,mmap=True)['network']
                check(tuple(weights['final_1_higher.weight'].shape)==(int(axis.sum()),512),f'{s}/{split}/weights')
            glm_fields=[]
            if profile=='research':
                with h5py.File(next((root/'derivatives/glmsingle-tedana'/s/sessions[0]/'func').glob('*_model.h5'))) as h:
                    check('betasmd' in h and 'R2run' in h and 'HRFindex' in h,'GLMsingle contents')
                    glm_fields=sorted(h.keys())
            out['participants'][s]=dict(trials=len(t),sessions=len(sessions),splits=len(split_names),M=int(axis.sum()),
                    I=int(ind.sum()),I_outside_M=int((ind&~support).sum()),beta_shape=list(image.shape),glm_fields=glm_fields)
            print(f'checked {s}: {len(t)} trials; 13 splits',file=sys.stderr)
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    main()
