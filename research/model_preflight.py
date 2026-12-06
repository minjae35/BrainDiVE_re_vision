"""Offline probe of pinned external model files and one real training-image encoder pass."""
from braindive_site import path as site_path
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from integrate import HERE, STUDY

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--phase',choices=('encoder','generation'),default='encoder')
    ap.add_argument('--cache',type=Path,default=Path(os.environ.get('HF_HUB_CACHE',str(site_path('model_cache')))))
    ap.add_argument('--cuda',action='store_true')
    args=ap.parse_args()
    manifest=STUDY/'references/generation_audit/model_inputs.sha256'
    records=[line.split() for line in manifest.read_text().splitlines()]
    if args.phase=='encoder':
        records=[(h,p) for h,p in records if p.startswith('models--timm--')]
    deps=['timm','torchvision','safetensors']+(['open_clip','diffusers','transformers','accelerate'] if args.phase=='generation' else [])
    missing=[m for m in deps if importlib.util.find_spec(m) is None]
    output=dict(cache=str(args.cache),phase=args.phase,missing_imports=missing,missing_files=[],verified_files=0)
    for expected,rel in records:
        path=args.cache/rel
        if not path.is_file():
            output['missing_files'].append(rel)
            continue
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
                raise ValueError(f'Wrong historical model file: {path}')
        output['verified_files']+=1
    print(json.dumps(output,indent=2),flush=True)
    if missing or output['missing_files']:
        raise SystemExit(2)
    if args.phase=='generation':
        return  # artifact availability only
    _,rel=records[0]
    model_dir,_,expected_rev,_=rel.split('/')
    if (args.cache/model_dir/'refs/main').read_bytes()!=expected_rev.encode('ascii'):
        raise ValueError('Offline timm resolution would select another revision')
    os.environ['HF_HUB_CACHE']=str(args.cache)
    if os.environ.get('HF_HUB_OFFLINE')!='1':
        raise RuntimeError('Use axon-python to enforce offline input resolution')
    import timm
    import torch
    import laion_fmri
    import numpy as np
    from laion_pipeline.dataset import build_higher_readout,clip_normalize
    from laion_pipeline.train import make_backbone,embedding_of
    if timm.__version__!='1.0.31':
        raise ValueError(f'Unexpected timm {timm.__version__}')
    if args.cuda and (not os.getenv('SLURM_JOB_ID') or torch.cuda.device_count()!=1):
        raise ValueError('Request a one-GPU Slurm job for the CUDA probe')
    device=torch.device('cuda:0' if args.cuda else 'cpu')
    s='sub-01'
    with np.load(STUDY/'cache'/f'{s}_replication_higher.npz') as z:
        name=str(z['train_image'][0])
    state=torch.load(STUDY/'runs'/s/'full100/real/00100.chkpt',map_location='cpu',weights_only=True)['network']
    head=build_higher_readout(state['final_1_higher.weight'].shape[0])
    head.load_state_dict(state,strict=True)
    head=head.to(device).eval()
    with laion_fmri.load_stimuli() as stimuli:
        image=clip_normalize(np.asarray(stimuli.images.get(name,as_displayed=True)))
    with torch.inference_mode():
        model=make_backbone(device)
        emb=embedding_of(model,torch.from_numpy(image[None]).to(device))
        # The frozen trainer supplies the CLIP vector to each feature slot.
        predicted=head.forward_higher(emb,emb,emb,["1"])
        if predicted.shape!=(1,len(state['final_1_higher.bias'])) or not torch.isfinite(predicted).all():
            raise ValueError('Invalid one-image forward')
    print(f'{s} {device}: trained readout and real image, {tuple(predicted.shape)}')
if __name__=='__main__':
    main()
