from types import SimpleNamespace
import nibabel as nib
import numpy as np
import pytest
from independent_grid import beta_block,on_grid
from laion_pipeline.dataset import HigherVisualDataset
from laion_pipeline.preprocess import zscore_session

def test_c_order_and_trial_order():
    x=np.arange(3*4*5*2,dtype='float32').reshape(3,4,5,2)
    mask=np.zeros((3,4,5),bool)
    mask[1,0,2]=mask[0,3,1]=True
    np.testing.assert_array_equal(beta_block(nib.Nifti1Image(x,np.eye(4)),mask,0,2),x[mask].T)

def test_wrong_affine(tmp_path):
    a=nib.Nifti1Image(np.zeros((3,4,5)),np.eye(4))
    affine=np.eye(4); affine[1,3]=2
    p=tmp_path/'b.nii'
    nib.save(nib.Nifti1Image(np.zeros((3,4,5)),affine),p)
    with pytest.raises(ValueError,match='coordinates'):
        on_grid(a,p)

@pytest.mark.parametrize('order',[[-1,0,1],[-1,0,2],[0,1,3],[0,0,1],[True,False,True],[[0],[1],[2]],[0.,1.,2.]])
def test_invalid_control(order):
    a=SimpleNamespace(train_image=np.array(['a','b','c']),train_beta=np.arange(6).reshape(3,2))
    with pytest.raises(ValueError,match='permutation'):
        HigherVisualDataset(a,'train',beta_order=order)

def test_valid_control():
    a=SimpleNamespace(train_image=np.array(['a','b','c']),train_beta=np.arange(6).reshape(3,2))
    ds=HigherVisualDataset(a,'train',beta_order=[2,0,1])
    np.testing.assert_array_equal(ds.beta,a.train_beta[[2,0,1]])

def test_train_normalization_invariant_to_test():
    x=np.arange(40,dtype=np.float32).reshape(8,5)
    rows=np.arange(5)
    before,_=zscore_session(x,rows)
    x[5:]=np.nan
    after,_=zscore_session(x,rows)
    np.testing.assert_array_equal(before[rows],after[rows])

def test_mixed_four_and_twelve_repeats(monkeypatch):
    from laion_pipeline import opa_repeats
    ids=np.array(['train-1','train-2']+['a']*12+['b']*4)
    raw=np.arange(len(ids),dtype=np.float32)[:,None]
    monkeypatch.setattr(opa_repeats,'session_betas',lambda sub,columns: [(ids,raw)])
    z,_=zscore_session(raw,np.array([0,1]))
    expected=np.stack([z[ids==n].mean(0) for n in ('a','b')])
    blocks=opa_repeats.repeat_betas(None,[0],{'train-1','train-2'},['a','b'],expected,[12,4])
    assert blocks['raw'].shape==(2,12,1)
    np.testing.assert_array_equal(blocks['raw'][0,:,0],raw[ids=='a',0])
    assert np.isnan(blocks['raw'][1,4:]).all()
    with pytest.raises(ValueError,match='more trials'):
        opa_repeats.repeat_betas(None,[0],{'train-1','train-2'},['a','b'],expected,[11,4])
