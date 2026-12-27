from pathlib import Path
import sys
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_swim2_domain import identify,domain
from v3_swim2_lineage import audit
from v3_split import swim2_conflict
from v3_location_probe import shift,scale_pixels
from v3_size_ablation import without_size


def test_swim2_pairs_and_conflicting_stroke():
    name='Swim2 ONLY/Butterfly/Above/DIVE_P016_FLY_ABOVE_20250626_002._SWIM2.MP4'
    a=identify(name)
    b=identify(name.replace('Above','Under').replace('ABOVE','UNDER'))
    assert a['folder']!=b['folder'] and a['recording']==b['recording']
    with pytest.raises(ValueError):identify(name.replace('Butterfly','Backstroke'))


def test_uncertain_view_not_promoted():
    u=[.3,0,0,.25,0,0]
    s=u[::-1]
    assert domain([u]*5)=='underwater'
    assert domain([s]*5)=='surface'
    assert domain([u]*4+[s])=='uncertain'
    with pytest.raises(ValueError):domain([u]*3)


@pytest.mark.parametrize('row',[{'source_sha256':'a'},{'parent_sha256':'a'},
    {'dataset':'sWiM-2'},{'source_url':'https://zenodo.org/records/19912136'}])
def test_swim2_exposure(row):
    assert swim2_conflict(row,{'a'})
    assert not swim2_conflict({'group':'unrelated'},{'a'})


def test_duplicated_window_is_one_original_interval():
    data=dict(source_sha256=['h']*2,track_ids=['1']*2,frame_ids=[[3,5],[5,7]],labels=[0,0],
              lengths=[2,2],mask=torch.ones(2,2,dtype=torch.bool),features=torch.zeros(4,32))
    r=audit(data,{'h':dict(estimate='uncertain')},{('h','1'):'quarantine_fixture'})
    assert r['groups']['quarantine_fixture/0']['original_frames']==3
    assert r['negative']==2
    assert all(w['action']=='quarantine' for w in r['swim2'])


def test_motion_interventions_preserve_mask_and_other_channels():
    x=torch.zeros(1,3,32)
    m=torch.tensor([[True,False,True]])
    x[:,:,1]=torch.log1p(torch.tensor(120.))/8
    x[:,:,30]=.45
    original=x.clone()
    y=shift(x,m,.1)
    s=scale_pixels(x,m,.5)
    assert torch.allclose(torch.expm1(s[:,:,1][m]*8),torch.tensor([60.,60.]))
    assert torch.equal(s[~m],x[~m]) and torch.equal(y[~m],x[~m])
    assert torch.equal(y[:,:,:30],x[:,:,:30]) and torch.equal(s[:,:,2:],x[:,:,2:])
    assert torch.equal(without_size((x,m))[0],without_size((s,m))[0])
    assert torch.equal(x,original)
