from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_concurrent_water import requests_for, crop, summarize, ANCHORS
from v3_concurrent_extract import stats
import torch


def sample(k):
    box=(.1,.1,.2,.2) if k==1 else (.8,.1,.9,.2)
    return dict(track=k,frames=list(range(16)),boxes=[box]*16,times=[i/10 for i in range(16)],x=torch.zeros(16,32))


def setup():
    data=dict(old=[sample(1)],new=[sample(1),sample(2)])
    rows=[dict(frame=f,track=k,scores=[int(k==1),0,0,int(k==2),0,0,0,0]) for f in ANCHORS for k in (1,2)]
    return data,rows


def test_distinct_crops_same_frame():
    data,rows=setup()
    req=requests_for(data)
    assert len(req)==3 and len(req[7])==2
    im=np.zeros((100,100,3),dtype=np.uint8)
    im[:,50:]=255
    assert crop(im,req[7][1]).max()==0
    assert crop(im,req[7][2]).min()==255
    summary=summarize(data,rows[::-1])
    assert summary['new']['counts']==dict(consistent_water=1,likely_other=1)
    assert summary['new']['unique_water_frames']==16


def test_water_frames_not_multiplied():
    data,rows=setup()
    for r in rows:r['scores']=rows[0]['scores']
    result=summarize(data,rows)['new']
    assert result['concurrent_water_frames']==result['unique_water_frames']==16
    assert result['counts']['consistent_water']==2


def test_reject_duplicate_missing_and_conflicting_crops():
    data,rows=setup()
    for invalid in (rows[1:],rows+rows[:1]):
        with pytest.raises(ValueError):summarize(data,invalid)
    data['new'][0]['boxes'][0]=sample(2)['boxes'][0]
    with pytest.raises(ValueError):requests_for(data)


def test_no_shot_or_identity_leakage():
    data,_=setup()
    data['observations']=[dict(frame=f,time=f/10,boxes={k:sample(k)['boxes'][f] for k in (1,2)},cut=False) for f in range(16)]
    assert stats(data,'new')['concurrent_frames']==16
    data['observations'][8]['cut']=True
    with pytest.raises(ValueError):stats(data,'new')
    data['observations'][8]['cut']=False
    data['observations'][8]['boxes'][2]=sample(1)['boxes'][8]
    with pytest.raises(ValueError):stats(data,'new')


def test_parity_catches_shifted_identity_and_feature_drift():
    from v3_concurrent_parity import compare
    a,b=sample(1),sample(1)
    a['view']=b['view']='surface'
    compare([a],[b])
    b['track']=2
    with pytest.raises(ValueError):compare([a],[b])
    b['track']=1
    b['x'][0,0]=.001
    with pytest.raises(AssertionError):compare([a],[b])


def test_frozen_detection_confidence_round_trip():
    from v3_concurrent_parity import Replay
    box=(.1,.2,.5,.6)
    replay=Replay([{'detections':[(box,.33456)]},{'detections':[]}])
    a,b=replay.predict([None,None])
    assert a.boxes.conf.tolist()==[.33456]
    assert a.boxes.xyxyn.tolist()==[list(box)]
    assert b.boxes.xyxyn.shape==(0,4)
