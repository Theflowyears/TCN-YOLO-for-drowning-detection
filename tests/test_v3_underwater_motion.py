from pathlib import Path
import sys

import numpy as np
import torch
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_underwater_motion import windows
from v3_underwater_probe import split,metrics
from v3_underwater_audit import permute


def frame(i,gray=10,box=(0.,0.,.5,.5)):
    return dict(frame=i,thumb=np.full((4,4),gray,np.uint8),box=box)


def test_gaps_are_explicit_and_windows_disjoint():
    result=list(windows(frame(i) for i in range(32) if i not in (3,10,19)))
    assert len(result)==2
    assert result[0][3] is None and result[1][3] is None
    ids=[r['frame'] for seq in result for r in seq if r is not None]
    assert len(set(ids))==len(ids)==29


@pytest.mark.parametrize('changed',[frame(8,90),frame(8,box=(.5,.5,1.,1.)),frame(12)])
def test_breaks_do_not_stitch(changed):
    a=[frame(i) for i in range(8)]
    assert not list(windows(a+[changed]+[frame(i) for i in range(13,20)]))


def test_block_purge_and_struggle_exclusion():
    rows=[dict(endpoint=k,frames=list(range(j*16,j*16+16))) for j,k in enumerate([0]*30+[1]*30+[2]*30)]
    vals=[]
    for i in range(5):
        tr,va=split(rows,i)
        vals.extend(va)
        assert all(rows[j]['endpoint']!=1 for j in tr+va)
        assert min(abs(a-b) for a in tr for b in va)>=3
    assert sorted(vals)==list(range(30))+list(range(60,90))


def test_permutation_keeps_missing_slots_and_marginals():
    x=torch.arange(48).view(2,8,3)
    mask=x[:,:,0]%2==0
    q=permute(x,mask,42)
    assert torch.equal(q[~mask],x[~mask])
    for r,s in zip(x,q):
        assert torch.equal(r,s[s[:,0].argsort()])


def test_auc_ties():
    result=metrics(torch.tensor([1,0]),torch.tensor([.5,.5]))
    assert result['auc']==result['ba']==.5


def test_motion_gap_boundary_from_observed_frames():
    from drone_rescue.temporal.motion import motion_descriptor
    from v3_pair import features
    patch=(np.random.default_rng(42).integers(0,255,(48,48),dtype=np.uint8),30)
    box=[.1,.1,.3,.3]
    gap=(180/30-168/30)*30
    assert gap>12
    expected=motion_descriptor(patch,patch,12)
    assert expected[23]==1
    np.testing.assert_array_equal(motion_descriptor(patch,patch,gap),expected)
    assert motion_descriptor(patch,patch,12.0001)[23]==0
    seq=[(168/30,box,patch),None,None,None,(180/30,box,patch)]
    x,m=features(seq)
    assert m.tolist()==[True,False,False,False,True]
    np.testing.assert_array_equal(x[-1,:24].numpy(),expected)


def test_history_shuffle_preserves_boundary_observations():
    from v3_motion_order import shuffle_history
    x=torch.arange(24).view(1,8,3)
    m=torch.tensor([[False,True,True,False,True,True,True,False]])
    y=shuffle_history(x,m,42)
    assert torch.equal(y[:,[1,6]],x[:,[1,6]])
    assert torch.equal(y[~m],x[~m])
    assert torch.equal(y[0].sort(dim=0).values,x[0])
