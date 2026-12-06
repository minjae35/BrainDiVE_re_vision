"""Measure version changes and stimulus-only cue coverage, without opening neural responses."""
import json
import h5py
import numpy as np
import pandas as pd
from integrate import HERE
from laion_fmri.splits import get_train_test_ids

def main():
    old=HERE/'views/base-v1/stimuli'
    new=HERE/'views/research/stimuli'
    meta=pd.read_csv(new/'task-images_metadata.csv').set_index('image_name',verify_integrity=True)
    labels=pd.read_csv(new/'task-images_desc-labels.csv')
    out={'embedding_changes':{},'label_support':{}}
    differences=[]
    for path in sorted(new.glob('*_embeddings.h5')):
        with h5py.File(old/path.name) as a,h5py.File(path) as b:
            np.testing.assert_array_equal(a['image_ids'].asstr()[:],meta.index)
            np.testing.assert_array_equal(b['image_ids'].asstr()[:],meta.index)
            np.testing.assert_array_equal(a['valid'][:],b['valid'][:])
            chunks=[np.any(a['embedding'][i:i+512]!=b['embedding'][i:i+512],axis=1) for i in range(0,len(meta),512)]
            changed=meta.index[np.concatenate(chunks)]
            differences.append(set(changed))
            out['embedding_changes'][path.name]=meta.loc[changed,'dataset'].value_counts().to_dict()
    out['same_changed_ids_in_all_models']=all(g==differences[0] for g in differences)
    cues={'F':'face faces facial portrait portraits selfie selfies','P':'scene scenes landscape landscapes room rooms street streets building buildings beach beaches forest forests mountain mountains cityscape cityscapes hallway hallways kitchen kitchens',
          'A':'abstract geometric geometrical shape shapes pattern patterns lines stripes spiral spirals',
          'I':'indoor indoors interior interiors room rooms hallway hallways kitchen kitchens office offices bathroom bathrooms',
          'N':'landscape landscapes mountain mountains forest forests beach beaches lake lakes river rivers valley valleys waterfall waterfalls'}
    good=labels.clicks_good+labels.noclicks_good
    selected=labels[good.ge(3) & (labels.clicks_good/good).ge(.75)]
    hits={key:set(selected.loc[selected.label.str.lower().isin(words.split()),'image_name']) for key,words in cues.items()}
    for scope,names in [('OOD',meta.index[meta.dataset=='OOD']),('shared_LAION',meta.index[(meta.dataset=='LAION')&(meta.unique_or_shared=='shared')])]:
        out['label_support'][scope]={k:[len(set(names)&(hits[a]-hits[b])),len(set(names)&(hits[b]-hits[a])),
                                      len(set(names)&hits[a]&hits[b])] for k,(a,b) in {'H1':('F','P'),'H2':('F','A'),'H3':('I','N')}.items()}
    out['assay']='Exact case-insensitive label terms of frozen caption lexicon; >=3 clicks_good+noclicks_good, >=75% clicked among good raters; each image counted once.'
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    main()
