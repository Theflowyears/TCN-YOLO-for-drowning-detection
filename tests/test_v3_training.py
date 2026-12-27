from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from v3_pair import align, split_track, window_labels, features
from train_paired_motion import training_targets, _train_motion_net, WaterMotionStdKinTCN
from run_v3 import floor, run
from types import SimpleNamespace


def test_reject_displaced_assignment():
    # A and B both prefer X. The only two-hit solution A-Y, B-X
    # would give each pair a non-best partner.
    a=(.2,0,.6,1)
    b=(.37,0,.77,1)
    y=(.04,0,.44,1)
    assert align([dict(gt=a),dict(gt=b)],[dict(track_id=1,box=a),dict(track_id=2,box=y)])==[None,None]


def test_wide_edge_projection():
    from v3_person_context import wide,match
    import numpy as np
    box=(0,0,.10,.20)
    im,tr=wide(np.zeros((200,400,3)),box)
    assert im.shape[:2]==(100,100)
    assert match(box,[],tr,[(0,0,.4,.4)])==(1,False)
    assert match(box,[box],tr,[(0,0,.4,.4)])==(0,True)
    assert match(box,[],tr,[])==(0,False)
    assert match(box,[],tr,[(0,0,.4,.4)]*2)==(2,True)


def test_unknowns_and_holes():
    mask=torch.tensor([[True,True,False,True,True]])
    y=torch.tensor([[1,-100,1,0,0]])
    labels,step=training_targets(y,mask,True)
    assert labels.tolist()==[0]
    assert step.tolist()==[[True,False,False,True,True]]
    assert training_targets(y,mask,False)[0].item()==1
    result=window_labels(y[0].tolist(),mask[0])
    assert result[1]==0 and result[0].tolist()==[1,-100,-100,0,0]


@pytest.mark.parametrize('m,y', [([True]*3,[0,1,-100]),([True,False,True],[1,0,1])])
def test_no_endpoint(m,y):
    mask=torch.tensor(m)
    assert window_labels(y,mask) is None
    with pytest.raises(ValueError):
        training_targets(torch.tensor([y]),mask[None],True)


def test_both_heads_receive_gradients():
    x=torch.randn(4,16,32)
    mask=torch.ones((4,16),dtype=torch.bool)
    mask[:,4]=False
    steps=torch.zeros((4,16),dtype=torch.long)
    steps[:,4:6]=-100
    steps[1::2,9:]=1
    net,loss,_=_train_motion_net(x,mask,steps,steps[:,-1],torch.full((4,),16),
        ['g0','g1','g2','g3'],None,model_type=WaterMotionStdKinTCN,epochs=1,lr=.001,
        label_smoothing=0.,seed=42,device='cpu',endpoint=True,no_perturb=True)
    assert torch.isfinite(torch.tensor(loss)).all()
    for head in (net.frame_head,net.head):
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in head.parameters())


def test_matching_ties_do_not_transfer():
    box=[0,0,.4,.4]
    obs=[dict(track_id=1,box=box)]
    assert align([dict(gt=box)]*2,obs)==[None,None]
    with pytest.raises(ValueError):
        align([dict(gt=box)],obs*2)


def test_clock_holes_and_person_change():
    seq=[dict(person=p,frame=f,detection=dict(track_id=t) if t else None)
         for f,(p,t) in enumerate(zip('aaaaaab',[1,None,None,None,1,2,2]))]
    assert [len(s) for s in split_track(seq,10)]==[5,1,1]
    seq[4]['detection']=None
    assert [len(s) for s in split_track(seq,10)]==[5,1,1]
    with pytest.raises(ValueError):
        list(split_track([seq[0],seq[-1]],10))


def test_empty_motion_never_observed():
    x,mask=features([None]*16)
    assert x.shape==(16,32) and not mask.any() and not x.any()


@pytest.mark.parametrize('a,b,c,n',[(2,1,1,6),(1,4,5,8),(0,0,14400,14400)])
def test_quota(a,b,c,n):
    assert floor(a,b,c)==n


@pytest.mark.parametrize('mode',['blind','select','freeze','evaluate'])
def test_research_cannot_be_promoted(mode):
    with pytest.raises(ValueError):
        run(SimpleNamespace(mode=mode))


def test_missing_detection_must_be_explicit():
    from run_v3 import check_coverage
    slots={('video','2',3),('video','2',6)}
    obs=[dict(frame=3,detections=[])]
    row=dict(source_sha256='video',track_id=2,observations=obs)
    with pytest.raises(ValueError,match='missing slots'):
        check_coverage([row],slots)
    obs.append(dict(frame=6,detections=[]))
    check_coverage([row],slots)
    with pytest.raises(ValueError,match='duplicate'):
        check_coverage([row,row],slots)


def test_pretrain_routes_only_compatible_fold_driver(monkeypatch):
    import run_v3
    calls=[]
    monkeypatch.setattr(run_v3,'call',lambda *args:calls.append(args))
    args=SimpleNamespace(mode='pretrain',branch='surface',device='cpu',seed=42,out=None)
    run(args)
    assert calls==[('v3_ssl_folds','--seed',42)]
    args.branch='aerial'
    with pytest.raises(ValueError,match='Aerial'):
        run(args)

