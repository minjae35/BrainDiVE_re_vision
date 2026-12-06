"""Map the four category guides into the frozen independent axis without image-task R2."""
import json
import os
import nibabel as nib
import numpy as np
from laion_fmri._paths import betas_path
from independent_grid import on_grid
from independent_inputs import BASE, OUT, context, file_sha
from integrate import install_text

FAMILIES={'face':'face','scene':'place','body':'body','text':'character'}

def target_columns(subject):
    _,rec,axis,_=context(subject,'replication')
    ref=nib.load(betas_path(BASE,subject,'ses-01'))
    roi=BASE/'derivatives/rois'/subject
    loc=BASE/'derivatives/localizers'/subject/'ses-4BarScreenfLoc/func'
    sources={}
    def selected(path):
        sources[str(path.relative_to(BASE))]=file_sha(path)
        return np.asarray(on_grid(ref,path).dataobj).ravel()[axis]
    columns={}
    for name,family in FAMILIES.items():
        parcels=sorted((roi/family).glob('*_mask.nii.gz'))
        z=selected(loc/f'{subject}_ses-4BarScreenfLoc_task-floc_space-T1w_res-1pt8_contrast-{family}VsOthers_stat-z_statmap.nii.gz')
        masks=[selected(p) for p in parcels]
        if not masks or any(not np.isin(m,[0,1]).all() for m in masks): raise ValueError(family)
        idx=np.flatnonzero(np.logical_or.reduce(masks)&np.isfinite(z)&(z>2))
        if not idx.size: raise ValueError(f'Empty target {subject} {name}')
        columns[name]=idx.tolist()
    if set.union(*(set(idx) for idx in columns.values()))!=set(range(len(axis))):
        raise ValueError('Guide union does not equal registered independent axis')
    return dict(subject=subject,width=len(axis),axis_sha256=rec['full_floc_indices_sha256'],
                columns=columns,sources=sources)

if __name__=='__main__':
    import laion_fmri
    os.umask(0o077)
    dest=OUT/'guides'
    dest.mkdir(parents=True,exist_ok=True)
    for subject in laion_fmri.get_subjects():
        data=target_columns(subject)
        path=dest/(subject+'.json')
        install_text(path,json.dumps(data,sort_keys=True)+'\n')
        print(subject,data['width'],{k:len(v) for k,v in data['columns'].items()},file_sha(path),flush=True)
