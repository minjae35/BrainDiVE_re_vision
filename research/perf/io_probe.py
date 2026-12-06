"""CPU study of deterministic image preprocessing reuse with fresh augmentations."""
import hashlib
import json
import random
import time
from types import SimpleNamespace
import numpy as np
import laion_fmri
from integrate import STUDY
from laion_pipeline.dataset import HigherVisualDataset

def passes(ds):
    hashes=[]
    elapsed=[]
    for seed in (971,972):
        random.seed(seed)
        h=hashlib.sha256()
        started=time.monotonic()
        for i in range(len(ds)):
            h.update(ds[i]['image'].numpy().tobytes())
        elapsed.append(time.monotonic()-started)
        hashes.append(h.hexdigest())
    return hashes,elapsed

from inputs import training_fixture
a=training_fixture(32)
with laion_fmri.load_stimuli() as stim:
    ds=HigherVisualDataset(a,'train',stim,augment=True)
    ref,before=passes(ds)
    start=time.monotonic()
    ds.preload()
    preload=time.monotonic()-start
    actual,after=passes(ds)
if ref!=actual or len(set(actual))!=2:
    raise ValueError('Augmentation changed or became constant')
print(json.dumps(dict(training_images=len(ds),uncached_seconds=before,preload_seconds=preload,
     cached_seconds=after,host_payload_bytes=sum(x.nbytes for x in ds.resized),augmented_digests=actual),indent=2))
