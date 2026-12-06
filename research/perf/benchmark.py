"""Local three-worker, synchronized Slurm benchmark on real BrainDiVE inputs."""
from braindive_site import REPO
from integrate import CODE, ORIGINAL as ORIGINAL_ROOT
import argparse
import hashlib
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

if os.getenv('SLURM_JOB_ID'):
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]=str(max(1,int(os.getenv('SLURM_CPUS_PER_TASK','6'))//3))

import numpy as np
import torch
from integrate import STUDY
from optimize import InvalidSample, EvaluationFeatures, ResizedImages, fit_epoch, generate_batch

from batch_search import allow_next, modes_at
MANIFEST = STUDY/'references/generation_audit'
PLAN = STUDY/'runs/replication/targets.json'
CKPT = STUDY/'runs/sub-01/full100/real/00100.chkpt'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, result):
    with path.open('x') as f:
        json.dump(result, f, allow_nan=False, indent=2)


def preflight():
    from laion_pipeline.guidance import ORIGINAL, load_original_pipeline_class
    from laion_pipeline.train import ORIGINAL_CODE
    from laion_pipeline.guidance_seeds import initial_latents, latent_sha256
    from integrate import verify
    verify('research')
    from prepare_models import PIN
    if digest(MANIFEST/'model_inputs.sha256')!=PIN: raise ValueError('Historical model manifest changed')
    for line in (MANIFEST/'source_inputs.sha256').read_text().splitlines():
        h,rel=line.split()
        if rel.startswith('original/') and digest(ORIGINAL_ROOT/rel.split('/',1)[1])!=h:
            raise ValueError(f'Pinned original source changed: {rel}')
    for line in (MANIFEST/'frozen_inputs.sha256').read_text().splitlines():
        h, rel = line.split()
        if STUDY/rel in (PLAN, CKPT) and digest(STUDY/rel) != h:
            raise ValueError(f'Changed research fixture: {rel}')
    if digest(PLAN)!='3008d72cb8a5e54eee03d478acfdcbd9242529c7ee178047773161042a577fdf' or digest(CKPT)!=json.loads(PLAN.read_text())['sub-01']['checkpoint_sha256']:
        raise ValueError('Invalid fixture')
    cache=Path(os.environ['HF_HUB_CACHE'])
    missing=[]
    from huggingface_hub import hf_hub_download
    for line in (MANIFEST/'model_inputs.sha256').read_text().splitlines():
        h,rel=line.split()
        repo=Path(rel).parts[0]
        if repo.startswith('models--laion--CoCa'):
            continue  # The timing benchmark does not use the evaluation classifier.
        p=cache/rel
        if not p.is_file():
            missing.append(rel)
            continue
        # Resolve the same branch the workers use. An explicit revision alone
        # would miss malformed refs/main in a manually provisioned cache.
        repo_id = repo.removeprefix('models--').replace('--', '/')
        filename = '/'.join(Path(rel).parts[3:])
        resolved = hf_hub_download(repo_id, filename, revision='main', cache_dir=str(cache), local_files_only=True)
        if Path(resolved) != p:
            raise ValueError(f'Offline main resolved to {resolved}, expected {p}')
        if digest(p)!=h:
            raise ValueError(f'Wrong model bytes or reference: {p}')
    if missing:
        raise FileNotFoundError(f'{cache}: missing {len(missing)} benchmark model files: '+', '.join(missing))
    from huggingface_hub import constants
    from diffusers import DPMSolverMultistepScheduler
    import timm
    if not constants.HF_HUB_OFFLINE or Path(constants.HF_HUB_CACHE)!=cache or timm.__version__!='1.0.31':
        raise ValueError('Offline model resolution or timm pin differs')
    load_original_pipeline_class()
    noise='\n'.join(latent_sha256(initial_latents(i,torch.float16,'cpu')) for i in range(1000))+'\n'
    if hashlib.sha256(noise.encode()).hexdigest()!='a4c99afc5841a99b8e5615202f50c41d82fc8647b04a953655d2c033c82331bb':
        raise ValueError('Seed identity changed')
    return dict(python=platform.python_version(), packages={s:version(s) for s in
                ['torch','torchvision','timm','diffusers','transformers','accelerate']},
                model_manifest=digest(MANIFEST/'model_inputs.sha256'),cache=str(cache),
                checkpoint=digest(CKPT),targets=digest(PLAN),original=digest(ORIGINAL),
                original_encoder=digest(ORIGINAL_CODE/'encoder_model_vit.py'),
                benchmark=digest(Path(__file__)), optimized=digest(CODE/'perf/optimize.py'),
                code={name:digest((CODE if name.startswith('perf/') else REPO)/name) for name in (
                    'perf/batch_search.py','perf/roi_probe.py','perf/full_floc.py','perf/full_floc_targets.py',
                    'perf/independent_inputs.py','perf/telemetry.py','laion_pipeline/train.py',
                    'laion_pipeline/guidance.py','laion_pipeline/dataset.py')})


def train_fixture(stim, device, backbone, folder, subject):
    from laion_pipeline.dataset import build_higher_readout
    from laion_pipeline.train import set_seed, WEIGHT_DECAY, learning_rate
    from torch.utils.data import DataLoader
    start=time.monotonic()
    from full_floc import FitDataset
    from independent_inputs import fit_data, list_digest
    names,betas,valid,_,sources,rec=fit_data(subject,'replication')
    fit_names=names[:128].copy()
    beta=betas[:128].copy()
    measured=valid[:128].copy()
    del names,betas,valid
    inputs=dict(subject=subject,split='replication',axis_sha256=rec['full_floc_indices_sha256'],
                fit_images_sha256=list_digest(fit_names),width=beta.shape[1],
                measured_fraction=float(measured.mean()),sessions=sources)
    fit_prepare=time.monotonic()-start
    resize_start=time.monotonic()
    resized=ResizedImages(stim, 128*3*224*224*4)
    ds=FitDataset(fit_names,beta,measured,resized.for_split(fit_names))
    resize_seconds=time.monotonic()-resize_start
    prepare=time.monotonic()-start
    baseline=None
    results=[]
    torch.backends.cudnn.benchmark = True  # same setting used by the historical trainer
    for mode in ['warmup','serial','optimized','optimized','serial']:
        set_seed(2026)
        head=build_higher_readout(beta.shape[1],trainable=True).to(device)
        groups=[{'params':[p for n,p in head.named_parameters() if ('higher' in n)==higher],
                 'weight_decay':wd} for higher,wd in [(True,WEIGHT_DECAY),(False,.015)]]
        opt=torch.optim.AdamW(groups,lr=learning_rate(1,100))
        loader=DataLoader(ds,batch_size=64,shuffle=True,num_workers=0,pin_memory=True)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t=time.monotonic()
        loss=fit_epoch(head,backbone,loader,opt,device,optimized=mode=='optimized')
        torch.cuda.synchronize(device)
        seconds=time.monotonic()-t
        if mode=='warmup':
            continue
        w=head.final_1_higher
        state=torch.cat([w.weight.detach().flatten(),w.bias.detach()]).cpu()
        if baseline is None:
            baseline=(loss,state)
        results.append(dict(mode=mode,seconds=seconds,items=128,loss=loss,
                       allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                       fit_close=torch.allclose(state,baseline[1],atol=1e-6,rtol=1e-5)
                       and bool(np.isclose(loss,baseline[0],atol=1e-6,rtol=1e-5)),
                       max_parameter_delta=float((state-baseline[1]).abs().max())))
    # Deterministic evaluation preprocessing on FIT images only. No holdout scores opened.
    from laion_pipeline.dataset import CLIP_MEAN, CLIP_STD
    from laion_pipeline.train import embedding_of
    names=list(map(str,fit_names))
    with torch.no_grad():
        cache=EvaluationFeatures(backbone,stim,device,resized=resized)
        t=time.monotonic()
        reference=[]
        for chunk in (names[:64],names[64:]):
            images=np.stack([(resized.get(n)*(1./255.)-CLIP_MEAN)/CLIP_STD for n in chunk])
            with torch.autocast('cuda'):
                reference.append(embedding_of(backbone,torch.from_numpy(images).to(device)).cpu())
        ref=torch.cat(reference)
        times=[time.monotonic()-t]
        for _ in range(2):
            t=time.monotonic()
            cached=cache.get(names)
            times.append(time.monotonic()-t)
        cache_result=dict(original_s=times[0],fill_s=times[1],hit_s=times[2],
                          max_abs=float((cached-ref).abs().max()),
                          consistent=torch.allclose(cached,ref,rtol=1e-5,atol=1e-6))
    from full_floc_targets import target_columns
    from roi_probe import audit
    targets=target_columns(subject)
    if inputs['axis_sha256']!=targets['axis_sha256'] or inputs['width']!=targets['width']:
        raise ValueError('Guide and readout axis mismatch')
    head.eval()
    x=torch.from_numpy(np.stack([(resized.get(n)*(1./255.)-CLIP_MEAN)/CLIP_STD for n in names[:2]])).to(device)
    gradients={roi:audit(backbone,head,torch.tensor(cols,device=device),x) for roi,cols in targets['columns'].items()}
    write(folder/'fit.json',dict(inputs=inputs,preload_seconds=prepare,fit_prepare_seconds=fit_prepare,
          resize_seconds=resize_seconds,runs=results,
          evaluation_features=cache_result,prospective_roi_gradients=gradients))


def sample_serial(pipe, backbone, readout, idx, seeds, device):
    from laion_pipeline.guidance import attach_grad_probe, generate, make_brain_tweak
    from laion_pipeline.guidance_seeds import initial_latents
    old=pipe.cond_fn
    log={}
    attach_grad_probe(pipe,log)
    pipe.brain_tweak=make_brain_tweak(backbone, readout, idx, log)
    try:
        result=generate(pipe,log,50,130,seeds[0],device,initial_latents(seeds[0],torch.float16,'cpu').to(device))
    finally:
        pipe.cond_fn=old
    if len(seeds)!=1 or not result['passed'] or not np.isfinite(result['image']).all():
        raise ValueError('Invalid serial reference')
    trace=[[s['response'],s['delta_norm']] for s in result['trace']]
    return result['image'][None], np.asarray(trace)[None]


def worker(rank, root, barrier):
    from laion_pipeline.guidance import load_original_pipeline_class,load_pipe,save_image
    from laion_pipeline.dataset import build_higher_readout
    from laion_pipeline.train import make_backbone
    from laion_pipeline.guidance_seeds import initial_latents,latent_sha256
    from PIL import Image

    folder=root/f'gpu-{rank}'
    folder.mkdir()
    device=torch.device('cuda',rank)
    torch.cuda.set_device(device)
    if 'A40' != torch.cuda.get_device_name(device).split()[-1]:
        raise ValueError(f'Unexpected allocated GPU {device}')
    t=time.monotonic()
    backbone=make_backbone(device)
    plan=json.loads(PLAN.read_text())['sub-01']
    readout=build_higher_readout(plan['width']).to(device).eval()
    readout.load_state_dict(torch.load(CKPT,map_location='cpu',weights_only=True)['network'], strict=True)
    pipe=load_pipe(load_original_pipeline_class(),device)
    torch.cuda.synchronize()
    import subprocess
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True)
    uuids={entry.split(',')[1].strip() for entry in apps.splitlines() if entry.split(',')[0].strip()==str(os.getpid())}
    if len(uuids)!=1:
        raise RuntimeError('Could not map worker PID to its physical GPU for telemetry')
    write(folder/'device.json',dict(uuid=uuids.pop(),pid=os.getpid(),name=torch.cuda.get_device_name(),
          init_seconds=time.monotonic()-t,vram_bytes=torch.cuda.get_device_properties(device).total_memory,
          tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,
          cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version()))
    # FIT-only images; keep the original gradient and input normalization for the reference.
    from inputs import training_fixture
    from laion_pipeline.dataset import clip_normalize
    from roi_probe import audit
    import laion_fmri
    training_names=training_fixture(2).train_image
    with laion_fmri.load_stimuli() as stim:
        samples=np.stack([clip_normalize(np.asarray(stim.images.get(str(n),as_displayed=True))) for n in training_names])
    x=torch.from_numpy(samples).to(device)
    check={roi:audit(backbone,readout,torch.tensor(plan['columns'][roi],device=device),x)
           for roi in ('face','text')}
    write(folder/'roi-gradient.json',check)
    # A failed batch gradient diagnostic disqualifies vectorized modes but must not hide serial timing.
    # Profile an untimed serial warm-up. Forward totals omit backward and scheduler work.
    idx=torch.tensor(plan['columns']['face'],device=device)
    events={}
    handles=[]
    for label,module in [('unet',pipe.unet),('vae_decoder',pipe.vae.decoder),('vit',backbone.model)]:
        pairs=events[label]=[]
        def before(module,args,pairs=pairs):
            pair=[torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)]
            pair[0].record()
            pairs.append(pair)
        def after(module,args,result,pairs=pairs):
            pairs[-1][1].record()
        handles.extend([module.register_forward_pre_hook(before),module.register_forward_hook(after)])
    warm=time.monotonic()
    try:
        sample_serial(pipe,backbone,readout,idx,[20+rank],device)
        torch.cuda.synchronize()
        write(folder/'profile.json',dict(wall_s=time.monotonic()-warm,forward_gpu_ms={
              k:sum(a.elapsed_time(b) for a,b in v) for k,v in events.items()}))
    finally:
        for handle in handles:
            handle.remove()
    # Prime each candidate shape separately; an OOM is also recorded in its timed run.
    max_width=int(os.environ.get('BRAINDIVE_MAX_BATCH','16'))
    candidates=modes_at(max_width)
    supported=1
    probes={}
    last_peak=None
    for mode,width in candidates.items():
        if mode in ('serial','bf16guide2'):
            continue
        torch.cuda.empty_cache()
        resident=torch.cuda.memory_allocated(device)
        free,total=torch.cuda.mem_get_info(device)
        if last_peak is not None and not allow_next(total, free, resident,last_peak,2):
            probes[mode]={'status':'headroom','free':free,'previous_peak':last_peak}
            break
        torch.cuda.reset_peak_memory_stats(device)
        try:
            generate_batch(pipe,backbone,readout,idx,list(range(256,256+width)),device)
            torch.cuda.synchronize()
        except (torch.cuda.OutOfMemoryError, InvalidSample) as exc:
            probes[mode]={'status':type(exc).__name__}
            break
        supported=width
        last_peak=torch.cuda.max_memory_allocated(device)
        probes[mode]={'status':'ok','peak_bytes':last_peak}
    write(folder/'capacity.json',dict(supported=supported,probes=probes))
    barrier.wait()
    common=min(json.loads((root/f'gpu-{r}/capacity.json').read_text())['supported'] for r in range(3))
    modes=modes_at(common)
    if 'bf16guide2' in modes:
        try:
            generate_batch(pipe,backbone,readout,idx,[256,257],device,True)
        except (torch.cuda.OutOfMemoryError,InvalidSample):
            pass
    torch.cuda.empty_cache()
    n=max(4,common)
    for rep,target in enumerate(['face','text']):
        idx=torch.tensor(plan['columns'][target],device=device)
        seeds=list(range(rank*n,(rank+1)*n))
        serial=folder/f'{rep}-serial'
        for mode in (modes if rep==0 else ['serial',*reversed(list(modes)[1:])]):
            dest=folder/f'{rep}-{mode}'
            dest.mkdir()
            width=modes[mode]
            barrier.wait()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            started=time.monotonic()
            generated=0.
            writing=0.
            peak=0
            try:
                for i in range(0,len(seeds),width):
                    chunk=seeds[i:i+width]
                    t=time.monotonic()
                    if mode=='serial':
                        images,traces=sample_serial(pipe,backbone,readout,idx,chunk,device)
                    else:
                        images,traces=generate_batch(pipe,backbone,readout,idx,chunk,device,mode=='bf16guide2')
                    torch.cuda.synchronize()
                    peak=max(peak,torch.cuda.max_memory_allocated(device))
                    generated+=time.monotonic()-t
                    t=time.monotonic()
                    for s,img,trace in zip(chunk,images,traces,strict=True):
                        save_image(img,dest/f'{s}.png')
                        write(dest/f'{s}.json',dict(seed=s,trace=trace.tolist(),latent_sha256=latent_sha256(initial_latents(s,torch.float16,'cpu'))))
                    writing+=time.monotonic()-t
                ended=time.monotonic()
                metrics=[]
                for s in seeds:
                    with Image.open(serial/f'{s}.png') as a, Image.open(dest/f'{s}.png') as b:
                        d=np.abs(np.asarray(a).astype('int16')-np.asarray(b).astype('int16'))
                    baseline=json.loads((serial/f'{s}.json').read_text())
                    same=json.loads((dest/f'{s}.json').read_text())
                    tr=np.asarray(same['trace'])
                    ref=np.asarray(baseline['trace'])
                    metrics.append(dict(seed=s,pixel_mae=float(d.mean()),pixel_max=int(d.max()),
                        trace_max_abs=float(np.max(np.abs(tr-ref))),
                        passed=bool(d.max()==0 and np.allclose(tr,ref,atol=1e-5,rtol=1e-4)
                                    and same['latent_sha256']==baseline['latent_sha256'])))
                    if mode=='serial':
                        from history import fixture
                        hist,png=fixture(target,s)
                        if digest(png)!=hist['png_sha256'] or hist['latent_sha256']!=same['latent_sha256']:
                            raise ValueError('Historical fixture identity mismatch')
                        with Image.open(png) as old, Image.open(dest/f'{s}.png') as new:
                            delta=np.abs(np.asarray(old).astype('int16')-np.asarray(new).astype('int16'))
                        old_trace=np.array([[v['response'],v['delta_norm']] for v in hist['trace']])
                        metrics[-1]['historical_pixel_mae']=float(delta.mean())
                        metrics[-1]['historical_pixel_max']=int(delta.max())
                        metrics[-1]['historical_trace_max_abs']=float(np.max(np.abs(tr-old_trace)))
                        metrics[-1]['historical_trace_close']=bool(np.allclose(tr,old_trace,atol=1e-5,rtol=1e-4))
                info=dict(status='ok',images=len(seeds),start=started,end=ended,generate_seconds=generated,
                          write_seconds=writing,peak_mib=peak/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                          consistency=metrics)
            except (torch.cuda.OutOfMemoryError, InvalidSample) as error:
                if mode=='serial':
                    raise
                info=dict(status='oom' if isinstance(error,torch.cuda.OutOfMemoryError) else 'invalid_sample')
            write(dest/'measurement.json',info)
            torch.cuda.empty_cache()
    del pipe, readout
    torch.cuda.empty_cache()
    barrier.wait()
    import laion_fmri
    with laion_fmri.load_stimuli() as stim:
        train_fixture(stim,device,backbone,folder,("sub-01","sub-03","sub-05")[rank])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--output',type=Path)
    a=ap.parse_args()
    metadata=preflight()
    if a.preflight:
        print(json.dumps(metadata,indent=2))
        return
    if not os.getenv('SLURM_JOB_ID') or torch.cuda.device_count()!=3 or not a.output:
        raise RuntimeError('Requires one Slurm allocation with exactly three visible A40 devices and --output')
    write(a.output/'environment.json',metadata)
    ctx=torch.multiprocessing.get_context('spawn')
    torch.multiprocessing.spawn(worker,args=(a.output,ctx.Barrier(3,timeout=900)),nprocs=3,join=True)

if __name__=='__main__':
    main()
