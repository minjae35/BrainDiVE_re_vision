from braindive_site import REPO
from integrate import ORIGINAL as ORIGINAL_ROOT
from types import SimpleNamespace
import csv
import json
import numpy as np
import pytest
import torch
from batch_search import modes_at,allow_next
from independent_inputs import add_fit
from optimize import fit_epoch
from test_perf import Head,Backbone
from laion_pipeline.train import set_seed

def collect(raw):
    ids=['a','outer-test','b','a','b','unused']
    lookup={'a':0,'b':1}
    sums=np.zeros((2,9))
    counts=np.zeros((2,9),np.int32)
    rep=np.zeros(2,np.int32)
    mean,std,valid=add_fit(ids,raw,lookup,sums,counts,rep)
    return mean,std,valid,sums,counts,rep

def test_holdout_and_missing_do_not_enter_fit_or_update():
    rng=np.random.default_rng(3)
    x=rng.normal(size=(6,9)).astype('float32')
    x[:,2]=np.nan
    x[0,3]=np.nan
    x[:,5]=6
    before=collect(x)
    x[[1,5]]=1e30
    after=collect(x)
    for a,b in zip(before,after): np.testing.assert_array_equal(a,b)
    assert before[4][:,2].sum()==0 and before[4][:,5].sum()==0
    assert before[4][0,3]==1
    np.testing.assert_array_equal(before[5],[2,2])
    def update(fixture,fill):
        set_seed(124)
        net=Head()
        b=Backbone()
        data=fixture[3]/np.maximum(1,fixture[4])
        data[fixture[4]==0]=fill
        batch=[dict(image=torch.randn(2,3,8,8),beta=torch.tensor(data,dtype=torch.float32),
                    valid_voxels=torch.tensor(fixture[4]>0))]
        fit_epoch(net,b,batch,torch.optim.AdamW(net.parameters()),torch.device('cpu'))
        return net.linear.weight
    torch.testing.assert_close(update(before,999.),update(after,-201.),atol=0,rtol=0)

def test_search_headroom():
    gib=1024**3
    assert allow_next(48*gib,39*gib,5*gib,12*gib,2)
    assert not allow_next(48*gib,20*gib,5*gib,17*gib,2)
    assert set(modes_at(8).values())=={1,2,4,8}
    assert max(modes_at(32).values())==32
    with pytest.raises(ValueError): modes_at(3)

def test_roi_reference_gradient_on_distinct_images():
    from roi_probe import audit
    b,h=Backbone(),Head()
    result=audit(b,h,torch.tensor([0,3,7]),torch.randn(2,3,16,16))
    assert result['passed'] and result['min_gradient_norm']>0

def test_holdout_uses_frozen_scales_and_marks_missing_voxels():
    from holdout import add_holdout
    sums=np.zeros((1,2)); counts=np.zeros((1,2),dtype=int); reps=np.zeros(1,dtype=int)
    add_holdout(['fit','hold','hold'],np.array([[-5.,4.],[6.,100.],[10.,0.]]),{'hold':0},
                np.array([4.,1.]),np.array([2.,5.]),np.array([True,False]),sums,counts,reps)
    assert counts.tolist()==[[2,0]] and reps.tolist()==[2]
    assert sums[0,0]/2==pytest.approx(2.,abs=2e-6)

def test_cpu_readout_class_is_verbatim_from_frozen_source():
    import ast
    from integrate import HERE
    def body(p):
        s=p.read_text()
        node=next(n for n in ast.parse(s).body if isinstance(n,ast.ClassDef) and n.name=='downproject_CLIP_split_linear')
        return ast.get_source_segment(s,node)
    assert body(REPO/'laion_pipeline/historical_readout.py')==body(ORIGINAL_ROOT/'encoder_model_vit.py')

def test_fold_support_matches_fit_with_missing_or_unobserved_measurements():
    from fold_coverage import support
    from independent_inputs import fit_statistics
    rng=np.random.default_rng(3)
    x=rng.normal(size=(81,19)).astype('float32')
    x[:18,:3]=np.nan
    x[:,0]=np.nan
    x[:,5]=3.
    x[:,7]*=1e-8
    idx=np.arange(0,81,2)
    np.testing.assert_array_equal(support(x,idx),fit_statistics(x[idx])[2])

def test_workload_forecast_has_no_extra_three_gpu_divisor(tmp_path):
    from telemetry import research_budget
    from integrate import HERE
    fit=dict(resize_seconds=3.,fit_prepare_seconds=2.,evaluation_features=dict(consistent=True),runs=[
        dict(seconds=t,items=128,fit_close=True,mode=m) for m,t in [('optimized',1),('serial',2)]])
    for rank in range(3):
        folder=tmp_path/f'gpu-{rank}'
        folder.mkdir()
        (folder/'capacity.json').write_text('{"supported": 4}')
        for rep in range(2):
            data=folder/f'{rep}-serial'
            data.mkdir()
            (data/'measurement.json').write_text(json.dumps(dict(consistency=[
                dict(historical_pixel_max=0,historical_trace_close=True,historical_trace_max_abs=0)])))
    result=research_budget(tmp_path,dict(training=[fit]*3,generation_hours_at_measured_rate={'140000':[140.,280.]}))
    assert result['fit_mode']=='optimized' and result['serial_history_equivalent']
    assert result['generation_static_wall_h']==[141.,282.]
    assert result['current_trainer_fit_wall_h'][0]==2*result['fit_compute_wall_h'][0]
    assert result['timing_only'] and not result['full_floc_sentinel_passed']
    assert result['current_fit_data_prep_and_generation_wall_h'][0]>result['current_fit_plus_generation_wall_h'][0]

def test_guide_check_uses_original_published_pixel_values(tmp_path):
    from PIL import Image
    from check_trained_guide import rgb8
    from laion_pipeline.guidance import save_image
    a=np.array([[[-.1,.5/255.,1.5/255.],[.5,1.,1.1]]],dtype='float32')
    p=tmp_path/'reference.png'
    save_image(a,p)
    with Image.open(p) as im:
        np.testing.assert_array_equal(np.asarray(im),rgb8(a))
