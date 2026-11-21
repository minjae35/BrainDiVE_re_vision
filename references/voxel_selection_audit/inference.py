"""Frozen checkpoint inference for replication metrics and existing PNG rankings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from laion_fmri.stimuli import load_stimuli
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from audit import ROOT, SUBJECTS, epoch
from laion_pipeline.dataset import HigherVisualDataset
from laion_pipeline.guidance_n25 import _normalized_batch
from laion_pipeline.metrics import voxel_ols_r2, voxel_r2
from laion_pipeline.preprocess import ReplicationArrays
from laion_pipeline.sub03_score import load_readout
from laion_pipeline.train import BATCH_SIZE, cache_path, embedding_of, make_backbone, predict


@torch.inference_mode()
def replication(out, model, device):
    with load_stimuli() as stimuli:
        resized = None
        metrics = {}
        for s in SUBJECTS:
            data = ReplicationArrays.load(cache_path(s))
            if resized is None:
                images = data.test_image
            else:
                np.testing.assert_array_equal(images, data.test_image)
            ds = HigherVisualDataset(data, "test", stimuli, resized=resized)
            if resized is None:
                ds._resized_chw(0)
                with ThreadPoolExecutor(12) as workers:
                    resized = list(tqdm(workers.map(ds._resized_chw, range(len(ds))),
                                        total=len(ds), desc="shared test resize"))
                ds.resized = resized
            ckpt = epoch(s, "replication")
            readout = load_readout(ckpt, data.n_higher_voxels, device)
            pred, obs = predict(readout, model, DataLoader(ds,batch_size=BATCH_SIZE),device)
            r2 = voxel_r2(pred,obs)
            np.testing.assert_allclose(r2,np.load(ckpt.parent/"voxel_r2.npy"),atol=4e-5,rtol=0)
            metrics[s] = np.stack([r2,voxel_ols_r2(pred,obs)])
        with out.open("xb") as f:
            np.savez_compressed(f,**metrics)


@torch.inference_mode()
def generated(out, model, device):
    table = pd.read_csv(ROOT.parent/"table1_20750/scored.csv.gz")
    assert len(table)==22000 and table.image.is_unique
    features = []
    for start in tqdm(range(0,len(table),16),desc="existing PNG inference"):
        images = []
        for p in table.image.iloc[start:start+16]:
            with Image.open(p) as im:
                images.append(np.asarray(im.convert("RGB"),dtype=np.float32)/255)
        embeddings = embedding_of(model,_normalized_batch(images,device))
        features.append(torch.nn.functional.normalize(embeddings,dim=1).cpu().numpy())
    with out.open("xb") as f:
        np.savez(f,features=np.concatenate(features),image=table.image.to_numpy(dtype=str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("replication","generated"))
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    device=torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False
    model=make_backbone(device)
    {"replication":replication,"generated":generated}[args.mode](args.output,model,device)
