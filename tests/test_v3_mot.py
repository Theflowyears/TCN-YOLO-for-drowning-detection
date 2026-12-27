from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_mot_pilot import plan
from v3_mot_verify import evidence,assignment


def annotation():
    return dict(tracks=[dict(id=5,category_id=1,video_id=1)],
        images=[dict(id=i,width=100,height=100,file_name=f'{i}.png',frame_index=i,
                    video_id=1,source={'frame_no':i,'video':'a'},date_time=f'2020-01-01T12:00:00.{33*i:03}') for i in range(6)],
        annotations=[dict(track_id=5,video_id=1,image_id=i,category_id=1,bbox=[0,0,20,20]) for i in range(6)])


def test_repeated_id_invalidates_whole_frame_and_breaks_sequence():
    d=annotation()
    d['annotations'].append(d['annotations'][2])
    p=plan(d,3)
    assert p['blocked_frames']==[2]
    assert [r['frame'] for r in p['clips'][0]['frames']]==[3,4,5]


def test_time_jump_breaks_mot_clip():
    d=annotation()
    d['images'][3]['date_time']='2020-01-01T12:00:10'
    assert not plan(d,4)['clips']


def test_no_lifejacket_only_in_people():
    d=annotation()
    d['tracks'][0]['category_id']=6
    for r in d['annotations']:r['category_id']=6
    assert not plan(d,3)['clips']


def test_cross_video_track_rejected():
    d=annotation()
    d['tracks'][0]['video_id']=4
    with pytest.raises(ValueError):plan(d,3)


def test_one_box_cannot_cover_two_people():
    box=[.1,.2,.3,.4]
    assert len(assignment({1:box,2:box},[dict(box=box)]))==1


def test_semantic_detects_missing_small_target():
    box=[0,0,.02,.02]
    f=dict(people={5:box},size=[1000,1000])
    assert list(evidence(f,dict(motion=[],semantic=[dict(box=box)])))==[('tiny','semantic_only')]

@pytest.mark.parametrize('weak,recover,cap',[(False,False,.55),(True,False,.50),(False,True,.35)])
def test_infeasible_alternative_cannot_block_unique_match(monkeypatch,weak,recover,cap):
    from v3_mot_eligible import tracker,eligible_assign
    from types import SimpleNamespace
    box=(0.,0.,.2,.2)
    track=SimpleNamespace(hist=[1],predicted_box=box)
    def candidate(cost):return SimpleNamespace(cost=cost,bbox=box),[1]
    monkeypatch.setattr(tracker,'_cost',lambda t,d,*args:d.cost)
    monkeypatch.setattr(tracker,'_distance',lambda a,b:0.)
    def match(alt):
        return eligible_assign([track],[candidate(cap-.01),candidate(alt)],weak=weak,recover=recover,
                               appearance=True,ratio_limit=3.,strict=True)[0]
    assert match(cap+.01)==[(0,0)]
    assert match(cap)==[]


def test_held_out_filters_remove_whole_day():
    from v3_mot_exposure import partitions
    clips=[dict(video=i,day=str(i//2),frames=[dict(id=i)]) for i in range(4)]
    records=[dict(id=i,matches={'v2_train':dict(exact=i==0)} if i%2==0 else {}) for i in range(4)]
    _,groups=partitions(clips,records)
    assert groups['exact_video']==['1','2','3']
    assert groups['exact_day']==['2','3']
    assert groups['similar_video']==['1','3']
    assert not groups['similar_day']
    with pytest.raises(ValueError):partitions(clips,records[:-1])


def test_mot_diagnostic_exposure_rejects_same_source():
    from v3_split import mot_conflict
    known=({'abc'},{'2020-08-27'},{'dji_1.mp4'})
    assert mot_conflict(dict(source_sha256='abc'),known)
    assert mot_conflict(dict(parent_sha256='abc'),known)
    assert mot_conflict(dict(group='sea-drones-see',video_id='DJI_1.MP4'),known)
    assert mot_conflict(dict(dataset='SeaDronesSee',session_id='2020-08-27:01'),known)
    assert not mot_conflict(dict(dataset='DVIDS',session_id='2020-08-27',video_id='DJI_1.MP4'),known)


def test_mot_exposure_incomplete_invalid(tmp_path):
    from v3_split import mot_exposure
    folder=tmp_path/'tracking/sea_mot'
    folder.mkdir(parents=True)
    (folder/'progress.json').write_text('{}')
    with pytest.raises(ValueError,match='missing MOT'):mot_exposure(tmp_path)


def test_resize_does_not_change_ground_truth():
    from v3_mot_resolution import transition
    f=dict(id=1,size=[1000,1000],people={1:[0,0,.01,.01],2:[.3,.3,.8,.8]})
    old=[dict(id=1,detections=[dict(box=f['people'][2])])]
    new=[dict(id=1,detections=[dict(box=f['people'][1])])]
    assert transition(dict(frames=[f]),old,new)=={'tiny_gained':1,'large_lost':1}


def test_omit_whole_day_recomputes_identity_assignment_totals():
    from v3_mot_exposure import influence
    rows=[dict(uid=str(i),old=dict(gt=10,pred=10,hits=10,idtp=7),
               new=dict(gt=10,pred=10,hits=10,idtp=v)) for i,v in enumerate((8,9,6))]
    r=influence(rows,{'0':'day1','1':'day1','2':'day2'})
    assert r['omit_day']['day1']['idf1']==pytest.approx(-.1)
    assert r['omit_day']['day2']['idf1']==pytest.approx(.15)
    with pytest.raises(ValueError):influence(rows,{'0':'day1','1':'day1'})


def test_highres_requires_consistent_inference_code(monkeypatch):
    import v3_highres as h
    code={'scripts/v3_highres.py':'abc'}
    monkeypatch.setattr(h,'provenance',lambda:code)
    a=dict(code=code,detector_size=960)
    b=dict(code={'old':'xyz'})
    assert h.validate({'motion':a,'semantic':a})==960
    assert h.validate({'motion':b})==640
    for streams in ({'motion':a,'semantic':b},{'motion':dict(code=code)},
                    {'semantic':dict(b,detector_size=960)}):
        with pytest.raises(ValueError):
            h.validate(streams)


def test_highres_changes_only_detector_size(monkeypatch):
    import v3_highres as h
    monkeypatch.setattr(h,'Scorer',lambda *args,**kwargs:(args,kwargs))
    assert h.large('det','tcn',imgsz=640,tiled=True)==(('det','tcn'),dict(imgsz=960,tiled=True))
    with pytest.raises(ValueError):
        h.large(imgsz=768)
