"""Translate historical per-voxel train-repeat decisions to independent full-grid coordinates."""
import csv
import hashlib
import io
import json
from pathlib import Path
import laion_fmri
import numpy as np
from laion_pipeline.masks import higher_visual_mask
from laion_pipeline.generalization_queue import SPLITS
from integrate import HERE, STUDY, install_text, sha

def main():
    src=STUDY/'references/voxel_selection_audit'
    sums={k:v for v,k in (l.split() for l in (src/'SHA256SUMS').read_text().splitlines())}
    table=io.StringIO()
    w=csv.writer(table,delimiter='\t',lineterminator='\n')
    w.writerow(['subject','split','selection_npz','archive_row','source_sha256','n_I','n_S_within_I','index_sha256_le_i8'])
    for s in laion_fmri.get_subjects():
        ind=np.load(HERE/'axes'/(s+'_full_floc.npy'))
        sub=laion_fmri.load_subject(s)
        m=np.flatnonzero(sub.get_brain_mask(source='rsquare'))[higher_visual_mask(sub)]
        union=np.union1d(m,ind)
        archive=src/(s+'_selection.npz')
        digest=sha(archive)
        if digest!=sums[archive.name]:
            raise ValueError(archive)
        with np.load(archive) as z:
            np.testing.assert_array_equal(union[z['fLoc_union']],ind)
            np.testing.assert_array_equal(union[z['model']],m)
            if z['chosen'].shape!=(len(SPLITS)+1,len(union)):
                raise ValueError(s)
            for j,split in enumerate(('replication',*SPLITS)):
                selected=ind[z['chosen'][j,z['fLoc_union']]]
                fingerprint=hashlib.sha256(selected.astype('<i8').tobytes()).hexdigest()
                w.writerow([s,split,archive,j,digest,len(ind),len(selected),fingerprint])
    install_text(HERE/'outer-repeat-selection.tsv',table.getvalue())
if __name__=='__main__':
    main()
