"""Reconcile archived candidate keys and confirm the GLMsingle bundle coordinates on Axon."""
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
import h5py
import laion_fmri
import nibabel as nib
import numpy as np
from integrate import HERE,STUDY
from laion_fmri._paths import betas_path

def main():
    with gzip.open(STUDY/'runs/table1_20750/scored.csv.gz','rt') as f:
        scores=list(csv.DictReader(f))
    key=lambda r:(r['subject'],r['target'],int(r['gamma']),int(r['seed']))
    observed={key(r) for r in scores}
    expected={(s,t,g,n) for s in laion_fmri.get_subjects() for t in ('scene','face','body','text')
              for g,k in [(100,100),(130,1000)] for n in range(k)}
    if observed!=expected or len(scores)!=len(expected) or len(set(r['image'] for r in scores))!=len(expected):
        raise ValueError('Scored generation grid differs')
    prefix='/workspace/BrainDiVE_re_vision/runs/'
    buckets=Counter(r['image'].removeprefix(prefix).split('/')[0] for r in scores)
    with (STUDY/'references/readiness/data/generated.csv.gz').open('rb') as f:
        import pandas as pd
        prior=pd.read_csv(f,compression='gzip')
    archived=set((s,t,100,int(n)) for s,t,n in prior[['subject','target','seed']].itertuples(index=False,name=None))
    old={key(r) for r in scores if r['image'].startswith(prefix) and not r['image'].startswith(prefix+'table1_20750/')}
    if archived!=old or len(old)!=1250 or len(old)!=len(prior):
        raise ValueError('Historical pilot keys or counts differ')
    grid={}
    base=Path(laion_fmri.get_data_dir())
    for s in laion_fmri.get_subjects():
        ni=betas_path(base,s,'ses-01')
        folder=ni.parent
        def volume(pattern):
            return np.asanyarray(nib.load(next(folder.glob(pattern))).dataobj).ravel()
        r2=volume('*desc-R2_statmap.nii.gz')
        hrf=volume('*HRFindex_dseg.nii.gz')
        active=np.flatnonzero((r2!=0)|(hrf!=0))
        image=nib.load(ni)
        flat=np.asarray(image.dataobj[...,0:2]).reshape(-1,2)
        with h5py.File(next(folder.glob('*_model.h5'))) as h:
            np.testing.assert_array_equal(h['R2'][:,0,0],r2[active])
            np.testing.assert_array_equal(h['HRFindex'][:,0,0],hrf[active])
            idx=np.load(HERE/'axes'/(s+'_full_floc.npy'))
            rows=np.flatnonzero(np.isin(active,idx))[::100]
            if h['betasmd'].shape[-1]!=image.shape[-1] or len(rows)==0:
                raise ValueError(s)
            np.testing.assert_allclose(h['betasmd'][rows,0,0,:2],flat[active[rows]],atol=1e-6,rtol=0,equal_nan=True)
            grid[s]=dict(session='ses-01',checked_voxels=len(rows),trials_compared=2,model_rows=len(active))
    print(json.dumps(dict(unique_scored=len(observed),reused=len(old),source_paths=buckets,glmsingle_grid=grid),indent=2))
if __name__=='__main__':
    main()
