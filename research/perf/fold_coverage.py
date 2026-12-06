"""Pre-fit support audit. Stream each session once across all registered outer splits."""
import argparse
import json
import numpy as np
from laion_fmri.splits import get_train_test_ids
from laion_pipeline.preprocess import STD_EPS
from independent_inputs import AXIS_TABLE, context, fit_statistics, list_digest, rows, session_input

def support(x, idx):
    # Two known finite FIT observations separated by d imply population SD >= d/sqrt(2*n).
    sample=x[idx[:16]]
    finite=np.isfinite(sample)
    hi=np.where(finite,sample,-np.inf).max(axis=0).astype(np.float64)
    lo=np.where(finite,sample,np.inf).min(axis=0)
    certain=hi-lo>STD_EPS*np.sqrt(2*len(idx))
    if not certain.all():
        cols=np.flatnonzero(~certain)
        certain[cols]=fit_statistics(x[np.ix_(idx,cols)])[2]
    return certain

def one_subject(subject):
    sub,ref,axis,(base_train,base_test)=context(subject,'replication')
    folds={}
    for rec in rows(AXIS_TABLE):
        if rec['subject']!=subject: continue
        split=rec['split']
        train,test=(base_train,base_test) if split=='replication' else get_train_test_ids(split,subject)
        if (ref['full_floc_indices_sha256']!=rec['full_floc_indices_sha256']
            or any(list_digest(ids)!=rec[k+'_ids_sha256'] or len(set(ids))!=len(ids)
                   for k,ids in [('train',train),('test',test)]) or set(train)&set(test)):
            raise ValueError(f'Unexpected registration for {subject}/{split}')
        expected=sub.metadata.image_name.value_counts().reindex(train,fill_value=0).to_numpy()
        folds[split]=(dict(zip(train,range(len(train)))),np.zeros(len(train),np.int32),expected,
                      np.zeros((len(train),(len(axis)+7)//8),np.uint8))
    sessions=[]
    for ses in sub.get_sessions():
        ids,x,digest=session_input(sub,ses,axis,ref)
        sessions.append([ses,digest])
        available=np.packbits(np.isfinite(x),axis=1)
        for lookup,rep,_,bits in folds.values():
            idx=np.fromiter((i for i,name in enumerate(ids) if name in lookup),int)
            if len(idx)<2: raise ValueError(f'Too few FIT trials {subject} {ses}')
            ok=np.packbits(support(x,idx))
            dest=[lookup[ids[i]] for i in idx]
            np.bitwise_or.at(bits,dest,available[idx]&ok)
            np.add.at(rep,dest,1)
    result=[]
    for split,(lookup,rep,expected,bits) in folds.items():
        supported=np.unpackbits(bits,axis=1,count=len(axis))
        images=len(lookup)
        result.append(dict(subject=subject,split=split,images=images,voxels=len(axis),
                      missing_images=int((~supported.any(axis=1)).sum()),
                      missing_voxels=int((~supported.any(axis=0)).sum()),
                      repeat_counts_match=bool(np.all(rep>0) and np.array_equal(rep,expected)),
                      measured_fraction=float(supported.mean())))
    if len(result)!=13: raise ValueError('Expected 13 registered splits')
    return dict(subject=subject,sessions=sessions,folds=result)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('subjects',nargs='+')
    subjects=p.parse_args().subjects
    for subject in subjects:
        result=one_subject(subject)
        print(json.dumps(result),flush=True)
        if any(r['missing_images'] or r['missing_voxels'] or not r['repeat_counts_match'] for r in result['folds']):
            raise SystemExit('Independent-axis fit requires support review; see reported folds')
