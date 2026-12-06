"""Read beta columns on a participant's independent localizer grid, in C order."""
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np

CATEGORIES = ('face','place','body','character')

def on_grid(ref, path):
    im=nib.load(path)
    if ref.shape[:3] != im.shape[:3]:
        raise ValueError(f'Shape mismatch: {path}')
    corners=np.array(list(product(*[(0,n-1) for n in ref.shape[:3]])))
    errors=nib.affines.apply_affine(im.affine,corners)-nib.affines.apply_affine(ref.affine,corners)
    if np.linalg.norm(errors,axis=1).max() >= .001:
        raise ValueError(f'World coordinates differ: {path}')
    return im

def independent_mask(root, subject, ref):
    rois=Path(root)/'derivatives/rois'/subject
    loc=Path(root)/'derivatives/localizers'/subject/'ses-4BarScreenfLoc/func'
    base=f'{subject}_space-T1w_res-1pt8_label-'
    def parcel(path):
        values=np.asarray(on_grid(ref,path).dataobj)
        if not np.all(np.isfinite(values)) or not np.all((values==0)|(values==1)):
            raise ValueError(f'Invalid binary parcel: {path}')
        return values.astype(bool)
    evc=parcel(rois/'retinotopy'/(base+'EVC_mask.nii.gz'))
    combined=np.zeros(evc.shape,dtype=bool)
    for category in CATEGORIES:
        masks=sorted((rois/category).glob(base+'*_mask.nii.gz'))
        if not masks:
            raise ValueError(f'Missing parcel family: {category}')
        zfile=loc/f'{subject}_ses-4BarScreenfLoc_task-floc_space-T1w_res-1pt8_contrast-{category}VsOthers_stat-z_statmap.nii.gz'
        z=np.asarray(on_grid(ref,zfile).dataobj)
        combined |= np.logical_or.reduce([parcel(p) for p in masks]) & np.isfinite(z) & (z>2)
    return combined & ~evc

def beta_block(image, mask, start, stop):
    """A small contiguous trial block. Use sequential decompression for a whole session."""
    if mask.dtype!=bool or mask.shape!=image.shape[:3] or not 0<=start<stop<=image.shape[3]:
        raise ValueError('Invalid grid or trial interval')
    volumes=np.asarray(image.dataobj[...,start:stop])
    return volumes[mask,:].T
