from pathlib import Path
import sys
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_ssl_context import continuous
from v3_ssl_history import restore


def test_boundary_requires_adjacent_clock_same_track_and_location():
    prev=dict(track='1',times=[1.5],frames=[45],boxes=[[0,0,.4,.4]])
    cur=dict(track='1',times=[1.6],frames=[48],boxes=prev['boxes'])
    assert continuous(prev,cur,30)
    for change in (dict(track='2'),dict(frames=[51]),dict(times=[1.8]),dict(boxes=[[.6,.6,1,1]])):
        assert not continuous(prev,dict(cur,**change),30)


def test_correction_is_local_and_cannot_borrow_unallocated_frames():
    data=dict(features=torch.zeros(2,16,32),clips=['a','a'],validation_groups=[],
              frames=[list(range(16)),list(range(16,32))],track_ids=['1','1'],sources=['s','s'])
    vals=torch.zeros(2,32)
    vals[0,23]=1
    vals[1,27]=.75
    r=dict(source='s',track='1',frames=data['frames'][1],context=[14,15],values=vals.tolist())
    fixed,n=restore(data,[r])
    assert n==1 and fixed['features'].sum()==1.75 and data['features'].sum()==0
    assert restore(dict(data,validation_groups=['a']),[r],True)[1]==0
    for change in (dict(track_ids=['2','1']),dict(sources=['other','s']),dict(clips=['b','a'])):
        with pytest.raises(ValueError):restore(dict(data,**change),[r])
    with pytest.raises(ValueError):restore(data,[r,r])
    with pytest.raises(ValueError):restore(data,[dict(r,context=[17,18])])
