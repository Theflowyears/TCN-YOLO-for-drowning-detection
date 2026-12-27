from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_detector_frames import keyframes, pick, labels, recording
from v3_detector_head import image_labels, score


def test_cut_recording_id():
    assert recording('DJI_0915_0002_40m_1')==recording('DJI_0915_0002_40m_2')==2
    with pytest.raises(ValueError):
        recording('DJI_0804_0002_40m_1')


@pytest.mark.parametrize('attribute',[{'keyframe':False},{'occluded':True}])
def test_partially_valid_frame_is_not_a_negative(attribute):
    row=dict(image_id=5,category_id=1,attributes=dict(keyframe=True,occluded=False))
    ann=dict(categories=[dict(name='person',id=1)],
             images=[dict(id=5,file_name='DJI_0915_0007_40m_000010.PNG')],
             annotations=[row])
    assert keyframes(ann)['DJI_0915_0007_40'][10]==1
    ann['annotations'].append(dict(row,attributes={**row['attributes'],**attribute}))
    assert not keyframes(ann)


def test_sample_never_reuses_ssl_frame_or_incomplete_target_set():
    available={i:1 for i in range(12)}
    available[7]=2
    selected=pick(available,{1,3},[(640,360,{0:None})]*12)
    assert len(set(selected))==4 and not set(selected)&{1,3,7}
    assert pick({},set(),[])==[]


def test_letterbox_coordinates_match_source():
    im=np.zeros((1012,1920,3),dtype=np.uint8)
    im[:,:,2]=255
    rgb,truth=image_labels(im,labels({3:(.25,0,.75,1)}))
    assert rgb.shape==(3,416,768)
    assert truth[0].tolist()==pytest.approx([.5,207.5/416,.5,405/416])
    assert rgb[:,5,0].tolist()==[1,0,0]
    with pytest.raises(ValueError):
        image_labels(im,'')


def test_one_to_one_ap_and_cutoff():
    a=[0,0,.2,.2]
    b=[.5,.5,1,1]
    row=dict(truth=[a,b],pred=[dict(box=a,score=.8),dict(box=a,score=.7),dict(box=b,score=.1)])
    s=score([row],.5)
    assert (s['hits'],s['false'],s['recall'])==(1,1,.5)
    assert s['ap101']==pytest.approx((51+50*2/3)/101)


def test_empty_predictions_and_missing_labels():
    assert score([dict(truth=[[0,0,1,1]],pred=[])],.3)['ap101']==0
    with pytest.raises(ValueError):
        score([], .5)


@pytest.mark.parametrize('file,expected',[
    ('DJI_0915_0009_60m_5_000016.jpg',('DJI_0915_0009_60m_5',16)),
    ('surf_aer_rev_DJI_0915_0002_40m_2-000818-31.jpg',('DJI_0915_0002_40m_2',818)),
    ('maritime_small_DJI_0915_0007_40m_000245_tile.jpg',('DJI_0915_0007_40',245)),
    ('DJI_0804_0001_30m_000001.jpg',None)])
def test_v2_frame_identity(file,expected):
    from v3_detector_exposure import parse_key
    assert parse_key(file)==expected


def test_local_difference_on_identical_background():
    from v3_detector_exposure import compare
    a=np.zeros((360,640,3),np.uint8)
    b=a.copy()
    b[175:185,315:325]=255
    scores=compare(a,b,[[.5,.5,.02,.03]])
    assert scores['target_mae'][0]>scores['scene_mae']>0


def test_duplicate_vs_unmatched():
    from v3_detector_o2m import classify
    p=[.1,.1,.3,.3]
    q=[.7,.7,.9,.9]
    pred=[dict(box=b,score=s) for b,s in [(p,.2),(p,.7),(q,.19),(q,.1)]]
    assert classify([dict(truth=[p],pred=pred)])==dict(duplicate=1,off_target=1)


def test_switch_after_detection_gap():
    from v3_detector_transitions import transitions
    box=[.1,.1,.3,.3]
    d=dict(box=box,confidence=.8)
    obs=[dict(frame=i,detections=[d]*n) for i,n in enumerate([1,0,2,1])]
    counts,events=transitions(dict(tracks=[1,None,2,2],detections=obs),[box]*4)
    assert counts==dict(strong_tracked=2,absent_gap=1,duplicate_switch=1)
    assert events[-1]['previous']==1 and events[-1]['track']==2
