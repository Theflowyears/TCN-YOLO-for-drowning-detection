"""Causal tracking mechanics and accounting. No V3 data dependencies."""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from drone_rescue.tracking.geometry import Detection
from drone_rescue.tracking.v3 import V3TrackManager,STAGES,_camera,_background

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_track_eval import Metrics,summary,evaluate,simulation


def obj(x=.2,confidence=.9,c=0):
    return Detection(c,(x,.2,x+.1,.35),confidence)


@pytest.mark.parametrize('stage',STAGES)
def test_same_identity_across_class_changes(stage):
    tr=V3TrackManager(30,stage)
    initial=tr.update([obj()],0)[0]
    t=tr.update([obj(.21,c=1)],3)[0]
    assert initial.track_id==t.track_id and len(t.samples)==2
    assert t.samples[-1].class_id==1
    assert t.bbox==obj(.21).bbox
    assert t.filtered_box and t.predicted_box and math.isfinite(t.uncertainty)


@pytest.mark.parametrize('stage',STAGES)
def test_expiry_closes_segment(stage):
    tr=V3TrackManager(30,stage)
    old=tr.update([obj()],0)[0]
    new=tr.update([obj()],13)[0]
    assert old.track_id!=new.track_id
    assert new.hits==1
    assert tr.finished_tracks()[0].track_id==old.track_id
    tr.clear_finished()
    assert tr.finished_tracks()==[]


@pytest.mark.parametrize('fps',[5,10,15,25,30,50,60,90,120,240])
def test_exact_boundary_independent_of_fps(fps):
    tr=V3TrackManager(fps)
    initial=tr.update([obj()],0)[0]
    last=round(.4*fps)
    assert tr.update([obj()],last)[0].track_id==initial.track_id
    assert tr.update([obj()],2*last+1)[0].track_id!=initial.track_id


@pytest.mark.parametrize('stage',STAGES[1:])
def test_timestamp_overrides_frame_index(stage):
    tr=V3TrackManager(120,stage)
    t=tr.update([obj()],10,timestamp=5)[0]
    assert tr.update([obj()],100,timestamp=5.1)[0].track_id==t.track_id
    assert tr.update([obj()],101,timestamp=5.501)[0].track_id!=t.track_id


def test_fixed_14_frame_regression():
    legacy,exact=V3TrackManager(60,'K0'),V3TrackManager(60,'Ktime')
    for m in (legacy,exact):
        m.update([obj()],0)
        m.update([obj()],18)
    assert legacy.active_track_ids()=={'1'}
    assert exact.active_track_ids()=={'0'}


@pytest.mark.parametrize('f,t',[(1,1.),(0,2.),(2,.4),(2,.5),(3,float('nan')),(4,float('inf'))])
def test_invalid_clock(f,t):
    m=V3TrackManager(25)
    m.update([obj()],1,timestamp=.5)
    with pytest.raises(ValueError):
        m.update([obj()],f,timestamp=t)
    assert m.last_frame==1 and m.last_time==.5


@pytest.mark.parametrize('bad',[0,-1,float('nan'),float('inf')])
def test_invalid_fps(bad):
    with pytest.raises(ValueError):
        V3TrackManager(bad)


@pytest.mark.parametrize('bad',[(0,.1,0,.2),(.3,.2,.2,.4),(.1,.1,1.5,1),(.1,-.1,.5,.5),(.1,.1,.5,float('nan'))])
def test_corrupt_boxes(bad):
    with pytest.raises(ValueError):
        V3TrackManager(25).update([Detection(0,bad)],0)


def test_weak_continuation():
    m=V3TrackManager(10)
    assert m.update([],0,low_confidence=(obj(confidence=.1),))==[]
    m.update([obj()],1)
    m.update([obj()],2)
    assert m.update([],3,low_confidence=(obj(confidence=.1),))[0].hits==3
    assert m.update([],4,low_confidence=(obj(x=.7,confidence=.1),))[0].hits==3


def test_duplicate_resolution():
    m=V3TrackManager(10)
    result=m.update([obj(confidence=.3),obj(confidence=.9),obj(.35)],0)
    assert len(result)==2 and m.duplicates==1
    assert result[0].last_confidence==.9


def test_ambiguous_freeze_and_restore():
    m=V3TrackManager(10)
    m.update([obj(.18),obj(.22)],0)
    ts=m.update([obj(.2)],1)
    assert len(m.unassigned_boxes)==1 and len(ts)==2
    assert all(t.last_index==0 and t.ambiguous for t in ts)
    assert all(t.hits==2 and not t.ambiguous for t in m.update([obj(.18),obj(.22)],2))


@pytest.mark.parametrize('delta,same',[(4,True),(5,True),(12,True),(13,False)])
def test_recovered_display_identity_never_transfers_state(delta,same):
    m=V3TrackManager(10)
    frame=np.zeros((150,200,3),dtype=np.uint8)
    m.update([obj()],0,frame=frame)
    a=m.update([obj()],1,frame=frame)[0]
    b=m.update([obj()],1+delta,frame=frame)[0]
    assert (a.identity==b.identity)==same
    assert (a.track_id==b.track_id)==(delta<=4)
    if delta>4:
        assert b.hits==1 and len(b.samples)==1


def test_unverified_recovery_rejected():
    m=V3TrackManager(10)
    m.update([obj()],0)
    before=m.update([obj()],1)[0]
    after=m.update([obj()],7)[0]
    assert before.identity!=after.identity


def test_recovery_checks_appearance():
    m=V3TrackManager(10)
    frame=np.zeros((200,200,3),np.uint8)
    m.update([obj()],0,frame=frame)
    before=m.update([obj()],1,frame=frame)[0]
    frame[:,:,2]=255
    after=m.update([obj()],7,frame=frame)[0]
    assert before.identity!=after.identity


def test_unstable_background_fallback():
    flat=np.zeros((180,320,3),np.uint8)
    m=V3TrackManager(10)
    for f in range(3):
        m.update([obj()],f,frame=flat)
    assert not m.camera['applied'] and m.camera['reason']=='too_few_features'
    assert m.active_track_ids()=={'0'}


def test_background_translation_and_mask():
    im=np.random.default_rng(10).integers(0,255,(180,320,3),dtype=np.uint8)
    before=_background(im,[])
    after=_background(np.roll(im,6,axis=1),[])
    mat,info=_camera(before,after)
    json.dumps(info,allow_nan=False)
    assert info['applied'] and info['points']>=30
    assert mat[0,2]==pytest.approx(6/320,abs=.003)
    assert not _camera(_background(im,[(0,0,1,1)]),after)[1]['applied']


def test_tracking_metrics():
    m=V3TrackManager(10)
    g=[dict(id='a',box=obj().bbox,distress=True)]
    stats=Metrics()
    stats.update(g,m.update([obj()],0))
    stats.update(g,[])
    stats.update(g,m.update([obj()],6))
    result=summary(stats.counts())
    assert result['idf1']==pytest.approx(2/5)
    assert result['fragments']==result['idsw']==1
    assert result['distress_coverage']==pytest.approx(2/3)
    assert result['dominant_track_coverage']==pytest.approx(1/3)
    assert summary(stats.counts(),True)['idf1'] is None


def test_competing_truth_boxes_only_credit_one_detection():
    stats=Metrics()
    g=[dict(id=str(k),box=obj().bbox) for k in range(2)]
    stats.update(g,V3TrackManager(10).update([obj()],0))
    result=summary(stats.counts())
    assert result['hits']==1 and result['idf1']==pytest.approx(2/3)


def test_synthetic_comparison_causal():
    results=evaluate(simulation()[0])
    assert results['K0']['gt']==results['K5']['gt']==80
    assert results['K0']['switches']>results['Ktime']['switches']
    assert results['K5']['duplicates']==1
    assert results['K5']['deferred']>0



def test_target_comparison_not_measurable():
    from v3_track_eval import tracking_targets
    scores={s:summary(Metrics().counts(),True) for s in STAGES}
    targets=tracking_targets(scores)['K5']
    assert targets['idf1'] is targets['coverage'] is targets['wrong_restores'] is None
    assert targets['idsw'] and targets['fragments']


@pytest.mark.parametrize('fault',['none','historical','overlap','alias','sha','unreviewed','incomplete','bad_box'])
def test_development_guard(tmp_path,monkeypatch,fault):
    import historical_holdouts
    import hashlib
    from v3_track_eval import validate_development
    path=tmp_path/'clip.mp4'
    path.write_bytes(b'not decoded for provenance test')
    source=hashlib.sha256(path.read_bytes()).hexdigest()
    item=dict(source_sha256=source,group='new',split='development')
    rows=[item]
    if fault=='alias':
        rows.append(dict(group='old',split='train',source_sha256='a'*64,parent_sha256=source))
    registry=tmp_path/'registry.jsonl'
    registry.write_text('\n'.join(map(json.dumps,rows)))
    monkeypatch.setattr(historical_holdouts,'protection',lambda root:dict(
        missing=[],blocked=dict(group=[],hash=[source] if fault=='historical' else [])))
    clip=dict(item,video=str(path),reviewed=fault!='unreviewed',license_ok=True,scene='crossing',
              annotation_source='human',complete_ids=fault!='incomplete',
              frames=[dict(frame=0,truth=[dict(id='1',box=(0,0,0,0) if fault=='bad_box' else obj().bbox)])])
    if fault=='sha':
        path.write_bytes(b'changed')
    if fault=='none':
        validate_development([clip],registry)
        assert clip['group']=='new'
    else:
        with pytest.raises(ValueError):
            validate_development([clip,clip] if fault=='overlap' else [clip],registry)


def test_saved_grid_integrity():
    from v3_track_parts import clip_from_row
    lab=dict(video='clip.mp4',group='x',events=[],event_targets=[])
    row=dict(video='clip.mp4',fps=30,frame_count=4,start_frame=0,end_frame=None,tracking=[
        dict(frame=k,detections=[],tracks=[],time=k/30) for k in (0,3)])
    assert len(clip_from_row(0,row,lab)['frames'])==2
    row['tracking'].pop()
    with pytest.raises(ValueError,match='grid'):
        clip_from_row(0,row,lab)



def test_unverified_candidates_do_not_fill_quota(tmp_path):
    from v3_dev_candidates import inventory
    import hashlib
    p=tmp_path/'video.webm'
    p.write_bytes(b'fixture')
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    source=dict(pageid=1,topic='aerial_surf',title='Example',source='test',status='pending_review',
                path=str(p),sha256=digest,blind=False)
    (tmp_path/'sources.json').write_text(json.dumps([source,dict(source,pageid=2,blind=True)]))
    result=inventory(tmp_path,set())
    assert len(result['candidates'])==1
    assert result['missing']['clips']==80 and result['missing']['groups']==12
    assert result['states']=={'pending_identity_review':1}
    assert inventory(tmp_path,{digest})['states']=={'excluded':1}

