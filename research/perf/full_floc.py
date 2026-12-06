"""Prospective fixed epoch-100 FIT-only encoder. All CLI writes are private."""
from braindive_site import REPO
from integrate import CODE, ORIGINAL as ORIGINAL_ROOT
import argparse
import fcntl
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from freeze_axes import list_digest
from independent_inputs import OUT, context, file_sha, fit_data, session_input
from optimize import ResizedImages, fit_epoch
from laion_pipeline.dataset import HigherVisualDataset, build_higher_readout
from laion_pipeline.train import BATCH_SIZE, SEED, WEIGHT_DECAY, learning_rate, make_backbone, set_seed

class FitDataset(HigherVisualDataset):
    def __init__(self, names, betas, valid, resized):
        super().__init__(SimpleNamespace(train_image=names,train_beta=betas),'train',resized=resized,augment=True)
        self.valid=valid

    def __getitem__(self, i):
        row=super().__getitem__(i)
        row['valid_voxels']=torch.from_numpy(self.valid[i])
        return row

def check_encoder():
    import timm
    from huggingface_hub import constants
    from laion_pipeline.dataset import ORIGINAL_CODE
    from prepare_models import MANIFEST,PIN
    if file_sha(MANIFEST)!=PIN: raise ValueError("Historical model manifest changed")
    (record,)= [line.split() for line in MANIFEST.read_text().splitlines()
              if 'models--timm--' in line]
    expected,rel=record
    repo,_,rev,name=Path(rel).parts
    cache=Path(constants.HF_HUB_CACHE)
    if (not constants.HF_HUB_OFFLINE or (cache/repo/'refs/main').read_bytes()!=rev.encode('ascii')
            or file_sha(cache/rel)!=expected or timm.__version__!='1.0.31'
            or file_sha(ORIGINAL_CODE/'encoder_model_vit.py')!='362c2eceab9ce9507af12bea80494df4b2e8b56e9c4a56bacdf86f49538ace55'):
        raise ValueError('Frozen B/16 runtime identity mismatch')
    return expected

def fit(subject,split,setup):
    import laion_fmri
    if not os.getenv('SLURM_JOB_ID') or torch.cuda.device_count()!=1:
        raise ValueError('Use a single allocated GPU for a production fit')
    weights=check_encoder()
    from full_floc_targets import target_columns
    guide=OUT/'guides'/(subject+'.json')
    if json.loads(guide.read_text())!=target_columns(subject):
        raise ValueError('Published guide columns differ from the registered axis and source ROIs')
    guide_hash=file_sha(guide)
    parent=OUT/'models'/subject
    parent.mkdir(parents=True,exist_ok=True)
    dest=parent/split
    with (parent/(split+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if dest.exists(): raise FileExistsError(dest)
        names,beta,valid,stats,src,rec=fit_data(subject,split,setup=setup)
        set_seed(SEED)
        device=torch.device('cuda:0')
        torch.backends.cudnn.benchmark=True
        backbone=make_backbone(device)
        set_seed(SEED)
        head=build_higher_readout(beta.shape[1],trainable=True).to(device)
        groups=[{'params':[p for n,p in head.named_parameters() if ('higher' in n)==higher],
                 'weight_decay':wd} for higher,wd in [(True,WEIGHT_DECAY),(False,.015)]]
        opt=torch.optim.AdamW(groups,lr=learning_rate(1,100))
        with laion_fmri.load_stimuli() as stim:
            resized=ResizedImages(stim,len(names)*3*224*224*4)
            data=FitDataset(names,beta,valid,resized.for_split(names))
        loader=torch.utils.data.DataLoader(data,batch_size=BATCH_SIZE,shuffle=True,num_workers=0,pin_memory=True)
        losses=[]
        # Use the historical backbone forward until A40 parity is established.
        for epoch in range(1,101):
            for g in opt.param_groups: g['lr']=learning_rate(epoch,100)
            losses.append(fit_epoch(head,backbone,loader,opt,device,optimized=False))
            print(epoch,losses[-1],flush=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            stage=Path(tmp)/'complete'
            stage.mkdir()
            torch.save({'network':head.state_dict()},stage/'00100.chkpt')
            mean,std,support=map(np.stack,zip(*stats))
            np.savez(stage/'normalizers.npz',mean=mean,std=std,support=support,sessions=[s for s,_ in src])
            files={p.name:file_sha(p) for p in stage.iterdir()}
            source=[Path(__file__),CODE/'perf/independent_inputs.py',CODE/'perf/optimize.py',
                    REPO/'laion_pipeline/dataset.py',REPO/'laion_pipeline/train.py',
                    CODE/'perf/full_floc_targets.py',ORIGINAL_ROOT/'encoder_model_vit.py']
            (stage/'receipt.json').write_text(json.dumps(dict(split=rec,session_inputs=src,files=files,
                fit_image_order_sha256=list_digest(names),guide_columns_sha256=guide_hash,seed=SEED,epochs=100,losses=losses,encoder_sha256=weights,
                observed_fraction=float(valid.mean()),torch=torch.__version__,cuda=torch.version.cuda,
                cudnn_benchmark=torch.backends.cudnn.benchmark,device=torch.cuda.get_device_name(device),
                code={str(p.relative_to(REPO)) if p.is_relative_to(REPO) else 'original/'+p.name:file_sha(p) for p in source}),indent=2))
            stage.rename(dest)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['cache','check-fit','fit'])
    ap.add_argument('subject')
    ap.add_argument('split',default='replication',nargs='?')
    args=ap.parse_args()
    setup=context(args.subject,args.split)
    sub,rec,axis,_=setup
    if args.action=='fit':
        fit(args.subject,args.split,setup)
    elif args.action=='cache':
        for ses in sub.get_sessions():
            _,_,h=session_input(sub,ses,axis,rec)
            print(sub.subject_id,ses,h,flush=True)
    else:
        n,b,m,*_=fit_data(args.subject,args.split,setup=setup)
        print(json.dumps(dict(fit_images=len(n),width=b.shape[1],observed_fraction=float(m.mean()))))

if __name__=='__main__':
    os.umask(0o077)
    main()
