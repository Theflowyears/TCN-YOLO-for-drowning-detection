from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_detector_geometry import merged, align, Detection
from v3_detector_trace import cause

A=(.1,.2,.2,.4)
B=(.6,.1,.8,.4)


def test_full_frame_merge_matches_detector_contract():
    f=dict(frame=12,time=.4,detections=[dict(box=b,confidence=c) for b,c in [(A,.2),(B,.7),(A,.8)]])
    out=merged(f)
    assert out['frame']==12 and out['time']==.4
    assert [d['box'] for d in out['detections']]==[list(A),list(B)]
    assert len(f['detections'])==3


def test_no_proposals():
    f=dict(frame=3,time=.1,detections=[])
    assert merged(f)==f


@pytest.mark.parametrize('score,tracks,deferred,ok,reason',[
    (.8,[A],[A],True,'accepted'),
    (.8,[A],[A],False,'pairing_rejected'),
    (.8,[B],[A],False,'tracker_deferred'),
    (.8,[B],[B],False,'other_strong'),
    (.15,[],[],False,'weak_only'),
    (None,[],[],False,'absent')])
def test_trace_attribution(score,tracks,deferred,ok,reason):
    det=[] if score is None else [Detection(0,A,score)]
    assert cause(A,det,tracks,deferred,ok)==reason


@pytest.mark.parametrize('wrong',['frames','source','track','clip','index'])
def test_matched_inputs_only(wrong):
    clip=('x',dict(sha256='a'),None,'idx',dict(frames=[1,2],track=0),None)
    old=dict(clip='x',frames=[1,2],index='idx',track=0,source='a',runs=dict(K=dict(detections=[])))
    assert align(clip,'K',old)==[]
    with pytest.raises(ValueError):
        align(clip,'K',{**old,wrong:None})


def test_deployment_gate_ignores_non_tiled_improvements():
    from run_v3 import detector_comparison
    old=dict(truth=128,hits=125,idsw=1,fragments=3,unmatched=5,raw=dict(frames=112),states=dict(paired=7))
    new=dict(old,hits=126,idsw=2,states=dict(paired=4,split=3))
    data=dict(scores={m+'_'+k:dict(tiled640=v,full640=old)
        for m in ('yolo26m','yolov8m') for k,v in [('current',old),('after',new)]})
    comparison=detector_comparison(data)
    assert comparison['yolo26m']['regressions']==['idsw','paired']
    assert not comparison['yolov8m']['selected']
    new['truth']=127
    with pytest.raises(ValueError):
        detector_comparison(data)
    new.update(truth=128,states=dict(paired=6))
    with pytest.raises(ValueError):
        detector_comparison(data)
