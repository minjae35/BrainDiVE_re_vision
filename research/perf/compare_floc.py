"""Check shared coordinates and training rows against the archived replication targets."""
import argparse
import json
import numpy as np
from independent_inputs import context, fit_data
from integrate import STUDY
from laion_pipeline.masks import higher_visual_mask, rsquare_brain_mask

def compare(subject):
    setup=context(subject,'replication')
    sub,_,axis,_=setup
    old_axis=np.flatnonzero(rsquare_brain_mask(sub))[higher_visual_mask(sub)]
    common,old_col,new_col=np.intersect1d(old_axis,axis,return_indices=True)
    if not len(common): raise ValueError('No shared coordinates')
    names,beta,valid,*_=fit_data(subject,'replication',setup=setup)
    path=STUDY/'cache'/f'{subject}_replication_higher.npz'
    with np.load(path,allow_pickle=False) as f:
        np.testing.assert_array_equal(names,f['train_image'])
        old=f['train_beta']
    n=0
    error=0.
    max_abs=0.
    within=0
    for i in range(0,len(names),64):
        rows=slice(i,i+64)
        a=old[rows][:,old_col]
        b=beta[rows][:,new_col]
        measured=valid[rows][:,new_col]&np.isfinite(a)
        delta=np.abs(a[measured].astype('float64')-b[measured])
        n+=delta.size
        error+=delta.sum()
        within+=int((delta<=1e-5).sum())
        max_abs=max(max_abs,float(delta.max()))
    return dict(subject=subject,train_images=len(names),common_voxels=len(common),finite_comparisons=n,
                mean_abs_difference=error/n,max_abs_difference=max_abs,n_abs_difference_le_1e_5=within)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('subject')
    print(json.dumps(compare(ap.parse_args().subject),indent=2))
