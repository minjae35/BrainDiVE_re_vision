"""Test exact displayed-pixel identity across frozen outer splits. No fMRI reads."""
import csv
import hashlib
import io
import struct
from collections import defaultdict
import h5py
import laion_fmri
from laion_fmri.splits import get_train_test_ids
from PIL import Image
import pandas as pd
from laion_pipeline.preprocess import replication_image_sets
from integrate import HERE, install_text

def main():
    p=HERE/'views/research/stimuli'
    meta=pd.read_csv(p/'task-images_metadata.csv')
    groups=defaultdict(list)
    with h5py.File(p/'task-images_stimuli.h5') as f:
        data=f['images']
        for start in range(0,len(data),32):
            for j,raw in enumerate(data[start:start+32]):
                with Image.open(io.BytesIO(bytes(raw))) as im:
                    rgb=laion_fmri.as_displayed_rgb(im)
                    sha=hashlib.sha256(struct.pack('>II',*rgb.size))
                    sha.update(rgb.tobytes())
                    groups[sha.hexdigest()].append(meta.image_name.iat[start+j])
    repeats={k:set(v) for k,v in groups.items() if len(v)>1}
    buf=io.StringIO()
    w=csv.writer(buf,delimiter='\t',lineterminator='\n')
    w.writerow(['subject','split','crossing_groups','affected_test_images'])
    for s in laion_fmri.get_subjects():
        for split in ['replication','tau','ood',*(f'{fam}_{i}' for fam in ('random','cluster_k5') for i in range(5))]:
            train,test=(replication_image_sets(meta,s) if split=='replication' else get_train_test_ids(split,s))
            train,test=set(train),set(test)
            cross=[g for g in repeats.values() if g&train and g&test]
            w.writerow([s,split,len(cross),sum(len(g&test) for g in cross)])
    install_text(HERE/'exact-image-crossings.tsv',buf.getvalue())
    install_text(HERE/'exact-image-groups.tsv','pixel_sha256\timage_name\n'+''.join(
        f'{k}\t{name}\n' for k,g in sorted(repeats.items()) for name in sorted(g)))
    print('images',len(meta),'unique displayed images',len(groups),'duplicate groups',len(repeats))
if __name__=='__main__':
    main()
