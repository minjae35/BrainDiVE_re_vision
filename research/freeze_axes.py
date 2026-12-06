"""Record independent voxel indices and exact split identities for subsequent fits."""
from braindive_site import REPO
from integrate import CODE
import csv
import hashlib
import io
import json
import os
from pathlib import Path

import laion_fmri
import nibabel as nib
import numpy as np
from laion_fmri._paths import betas_path
from laion_fmri.splits import get_train_test_ids
from laion_pipeline.preprocess import replication_image_sets
from independent_grid import independent_mask
from integrate import CATALOG_SHA, HERE, STUDY, LOADER, sha, install_text, verify

def list_digest(names):
    return hashlib.sha256(('\n'.join(names)+'\n').encode()).hexdigest()

def main():
    import pandas as pd
    verify('research')
    base=HERE/'views/research'
    if Path(laion_fmri.get_data_dir())!=base:
        raise ValueError('Use the research profile')
    catalog=pd.read_csv(base/'stimuli/task-images_metadata.csv')
    axes=HERE/'axes'
    axes.mkdir(exist_ok=True)
    table=io.StringIO()
    w=csv.writer(table,delimiter='\t',lineterminator='\n')
    w.writerow(['subject','split','n_train','n_test','train_ids_sha256','test_ids_sha256','split_file_sha256',
                'full_floc_indices_sha256','grid_affine_sha256','catalog_sha256','loader_commit','ordering'])
    catalog_hash=CATALOG_SHA  # Historical catalog referenced by the registered split table.
    for s in laion_fmri.get_subjects():
        ref=nib.load(betas_path(base,s,'ses-01'))
        idx=np.flatnonzero(independent_mask(base,s,ref)).astype('<i8')
        axis=axes/(s+'_full_floc.npy')
        if axis.exists():
            np.testing.assert_array_equal(np.load(axis,allow_pickle=False),idx)
        else:
            with axis.open('xb') as f:
                np.save(f,idx,allow_pickle=False)
        idxsha=sha(axis)
        affine_sha=hashlib.sha256(ref.affine.astype('<f8').tobytes()).hexdigest()
        for split in ['replication','tau','ood',*(f'{f}_{i}' for f in ('random','cluster_k5') for i in range(5))]:
            if split=='replication':
                tr,te=map(sorted,replication_image_sets(catalog,s))
                code=sha(REPO/'laion_pipeline/preprocess.py')
            else:
                tr,te=get_train_test_ids(split,s)
                code=sha(LOADER/'laion_fmri/splits/data'/s/(split+'.json'))
            w.writerow([s,split,len(tr),len(te),list_digest(tr),list_digest(te),code,idxsha,affine_sha,
                        catalog_hash,'cf5f97404f654410db75964210cefe5fa04f9d77',
                        'IDs UTF8 newline; replication sorted; otherwise loader order; voxel NPY C-flat'])
    if table.getvalue() != (CODE/'splits-and-axes.tsv').read_text():
        raise ValueError('Computed axes or split identities differ from registration')
if __name__=='__main__':
    os.umask(0o077)
    main()
