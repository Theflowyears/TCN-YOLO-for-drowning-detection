"""Transfer plumbing only. Synthetic targets are never behavior evidence."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_transfer import check_lineage,verify
from run_v3 import run,O,sha
import train_paired_motion as trainer

EMPTY=(set(),set(),set())


def fixture():
    groups=['dvids:'+str(i) for i in range(8)]
    return dict(validation_groups=[groups[-1]],clips=groups,sources=list('abcdefgh'),frames=[list(range(16))]*8)


def test_validation_exposure_is_not_blind():
    d=fixture()
    assert check_lineage(d,{('a','id',16):True},[],EMPTY)[1]==128
    with pytest.raises(ValueError,match='overlaps'):
        check_lineage(d,{('h','different_id',3):True},[],EMPTY)
    for split in ('blind','development','regression'):
        for key,value in [('parent_sha256','h'),('video_id','7'),('source_sha256','h'),('group','dvids:7')]:
            row=dict(group='other',split=split,source_sha256='other')
            row[key]=value
            with pytest.raises(ValueError,match='partition conflict'):
                check_lineage(d,{},[row],EMPTY)


@pytest.mark.parametrize('reserved',[({'dvids:7'},set(),set()),(set(),{'a'},set()),(set(),set(),{'1'})])
def test_reject_reserved_ssl(reserved):
    with pytest.raises(ValueError,match='reserved'):
        check_lineage(fixture(),{},[],reserved)


@pytest.mark.parametrize('mode,branch',[('train-motion','aerial'),('pretrain','surface'),('pair','surface')])
def test_only_surface_transfer(mode,branch):
    with pytest.raises(ValueError,match='E23d'):
        run(SimpleNamespace(mode=mode,branch=branch,ssl_fold=0))


@pytest.mark.skipif(not (O/'pretraining/E23d/42/fold0.pt').exists(),reason='needs local E23d archive')
def test_real_weight_cli_transfer(tmp_path,monkeypatch):
    weight,proof=verify(42,0,{},[],EMPTY)
    enc=torch.load(weight,weights_only=True,map_location='cpu')
    features=tmp_path/'synthetic.pt'
    target=tmp_path/'smoke.pth'
    x=torch.randn(8,16,32,generator=torch.Generator().manual_seed(42))
    mask=torch.ones(8,16,dtype=torch.bool)
    mask[:,4]=False
    y=torch.zeros(8,16,dtype=torch.long)
    y[:,2]=-100
    y[1::2,9:]=1
    torch.save(dict(transfer=proof,label_mode='endpoint_v3',feature_profile=trainer.MOTION_PROFILE,
                    splits=['train']*8,views=['surface']*8,groups=list('abcdefgh'),diagnostic_only=True,
                    features=x.flatten(0,1),mask=mask,lengths=torch.full((8,),16),frame_y=y.flatten()),features)
    args=['train_paired_motion','--features',str(features),'--out',str(target),'--branch','surface',
          '--relative-kin-std','--device','cpu','--seed','42','--no-perturb','--layers','2',
          '--hidden-dim','24','--dropout','.5','--epochs','1','--lr','0']
    monkeypatch.setattr(sys,'argv',args+['--initial',str(weight)])
    trainer.main()
    model=torch.load(target,map_location='cpu',weights_only=True)
    assert model['diagnostic_only'] and model['initial_sha256']==sha(weight)
    for k,v in enc['state_dict'].items():torch.testing.assert_close(v,model['state_dict'][k],rtol=0,atol=0)
    net=trainer.WaterMotionStdKinTCN(hidden_dim=24,layers=2,dilations=(1,2))
    net.fit_feature_norm(x,mask)
    for key in ('feat_mean','feat_std'):torch.testing.assert_close(model['state_dict'][key],getattr(net,key))
    for bad in (['--no-initial'],['--initial',str(features)]):
        monkeypatch.setattr(sys,'argv',args+bad)
        with pytest.raises(ValueError,match='matching E23d'):trainer.main()
