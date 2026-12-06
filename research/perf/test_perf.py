from types import SimpleNamespace
import numpy as np
import torch
from optimize import EvaluationFeatures, fit_epoch, generate_batch, higher_features, roi_responses
from laion_pipeline.train import set_seed


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hook_handlers=[]
        self.model=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,512))
        self.eval()
        self.requires_grad_(False)

    def forward(self, images):
        return [],self.model(images)


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear=torch.nn.Linear(512,9)

    def forward_higher(self, x, y, z, keys):
        return self.linear(torch.nn.functional.normalize(z,dim=1))


def test_paired_gradient():
    torch.manual_seed(33)
    b,h=Backbone(),Head()
    idx=torch.tensor([2,7])
    def run(images):
        z=higher_features(b,images)
        return torch.autograd.grad(-roi_responses(h,z,idx).sum(), images)[0]
    x=torch.randn(4,3,9,9,requires_grad=True)
    ref=torch.cat([run(y) for y in x.split(1)])
    torch.testing.assert_close(run(x),ref)


class Pipe:
    brain_tweak=None
    def _encode_prompt(self,prompt,device,n,cfg):
        return torch.zeros(1,3,4,device=device)
    def cond_fn(self,x,t,index,text,noise,scale):
        z=x.detach().requires_grad_(True)
        resp=self.brain_tweak(z[:,:3].float())
        grad=torch.autograd.grad(resp*scale,z)[0]
        return noise+grad,x
    def __call__(self,*,prompt_embeds,latents,**kw):
        for i in range(50):
            prediction,_=self.cond_fn(latents,None,i,None,torch.zeros_like(latents),130)
            latents=latents+prediction.detach()
        pixels=latents[:,:3].float().mean((2,3)).sigmoid().numpy()
        return SimpleNamespace(images=np.broadcast_to(pixels[:,None,None,:],(len(prompt_embeds),512,512,3)))


def test_batch_seeds_trace_and_permutation():
    b,h,p=Backbone(),Head(),Pipe()
    def run(seeds):
        return generate_batch(p,b,h,torch.tensor([0,2]),seeds,torch.device('cpu'))
    a,t=run([11,10])
    for j,k in enumerate([11,10]):
        ref,r=run([k])
        np.testing.assert_allclose(a[j],ref[0],atol=1e-4)
        np.testing.assert_allclose(t[j],r[0],atol=1e-5)
    assert p.brain_tweak is None


def test_eval_cache_lookup_preserves_ids():
    calls=[]
    def get(name,as_displayed):
        calls.append(name)
        return np.full((14,12,3),ord(name),np.uint8)
    cache=EvaluationFeatures(Backbone(),SimpleNamespace(images=SimpleNamespace(get=get)),torch.device('cpu'))
    z=cache.get(['b','a','b'])
    torch.testing.assert_close(cache.get(['a','b']),z[[1,0]])
    assert calls==['b','a']


def test_fit_equivalent_with_augmentation():
    b=Backbone()
    data=[dict(image=torch.randn(3,3,16,16),beta=torch.randn(3,9)) for _ in range(2)]
    def run(opt):
        set_seed(23)
        head=Head()
        optimizer=torch.optim.AdamW(head.parameters(),lr=.0003)
        loss=fit_epoch(head,b,data,optimizer,torch.device('cpu'),optimized=opt)
        return loss,head.linear.weight.detach()
    before,z=run(False)
    after,w=run(True)
    assert before==after
    torch.testing.assert_close(z,w,rtol=0,atol=0)


def test_schedule_complete_and_disjoint():
    from plan import plan
    grid=plan()
    cells=[r for r in grid if r[0]=='generate']
    assert len({tuple(r[2:5]) for r in cells})==140
    assert sum(r[-1]-r[-2] for r in cells)==140000
    assert sum(r[0]=='fit' for r in grid)==65


def test_summary_rejects_faster_inconsistent_and_oom(tmp_path):
    import json
    from telemetry import summarize
    def put(p,x):
        p.write_text(json.dumps(x))
    lines=['t,uuid,util,used_mib']
    for r in range(3):
        root=tmp_path/f'gpu-{r}'
        root.mkdir()
        uuid=f'GPU-{r}'
        lines.append(f'1.4,{uuid},50,2500')
        put(root/'device.json',{'uuid':uuid})
        put(root/'profile.json',{})
        put(root/'roi-gradient.json',dict(face=dict(passed=True),text=dict(passed=True)))
        put(root/'fit.json',{})
        for j in range(2):
            for mode,secs,ok in [('serial',4,True),('reuse1',3,True),('batch2',2,False),
                                  ('batch4',2,True),('bf16guide2',1,False)]:
                p=root/f'{j}-{mode}'
                p.mkdir()
                result=dict(status='ok',start=1,end=1+secs,images=4,peak_mib=23,reserved_mib=45,
                            generate_seconds=secs,write_seconds=0,consistency=[dict(passed=ok)])
                if mode=='batch4' and r==2:
                    result=dict(status='oom')
                put(p/'measurement.json',result)
    (tmp_path/'telemetry.csv').write_text('\n'.join(lines)+'\n')
    result=summarize(tmp_path)
    assert result['fixture_winner']=='reuse1'
    assert result['modes']['reuse1'][0]['images_s']==4
    assert result['modes']['batch4'][1]['passed'] is False


def test_resize_cache_eviction_and_exact_preprocessing():
    from optimize import ResizedImages
    calls=[]
    def get(name,as_displayed=True):
        calls.append(name)
        return np.full((12,14,3),ord(name),np.uint8)
    stim=SimpleNamespace(images=SimpleNamespace(get=get))
    b=Backbone()
    cache=ResizedImages(stim,224*224*3*4)
    for n in ['a','a','b','a']:
        cache.get(n)
    assert calls==['a','b','a']
    assert cache.nbytes==cache.max_bytes
    ref=EvaluationFeatures(b,stim,torch.device('cpu')).get(['a','b'])
    got=EvaluationFeatures(b,stim,torch.device('cpu'),resized=cache).get(['a','b'])
    torch.testing.assert_close(got,ref,rtol=0,atol=0)
