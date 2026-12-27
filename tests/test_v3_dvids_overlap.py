from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_dvids_overlap import overlaps
from v3_underwater_controls import inputs
import torch


def test_transcode_offset_and_near_duplicate():
    frames=[(i,1<<(i+16)) for i in range(3)]
    other=[(i+4,h^15) for i,h in frames]
    hits=list(overlaps({'a':frames,'b':other}))
    assert hits==[dict(uid='b',other='a',start=4,other_start=0,matching_seconds=3,runs=1)]


def test_short_or_nonconsecutive_resemblance_is_not_a_run():
    assert not list(overlaps({'a':[(1,8),(2,8),(4,8)],'b':[(1,8),(2,8),(4,8)]}))


def test_clock_control_excludes_all_motion_and_appearance():
    x=torch.ones(2,16,32)
    y=inputs(x,'clock')
    assert y.sum()==96 and y[:,:,[22,23,31]].all()
    z=inputs(x,'dynamic')
    assert z[:,:,8:].all() and not z[:,:,:8].any()
    assert x.all()


def test_distinct_files_in_same_session(tmp_path, monkeypatch):
    import json
    import v3_dvids_overlap as check
    monkeypatch.setattr(check,'OUT',tmp_path/'acquisition')
    monkeypatch.setattr(check,'protected',lambda: (set(),set(),set()))
    registry=tmp_path/'registry'
    registry.mkdir()
    rows=[dict(group_id='dvids:921312',sha=uid,path=uid+'.mp4') for uid in ('921312','922676')]
    (registry/'sources.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    assert [(uid,group) for uid,_,_,_,group in check.sources()]==[
        ('921312','dvids:921312'),('922676','dvids:921312')]


def test_water_cap_respects_integer_budget():
    from v3_water_inventory import capped
    assert capped([100]*6)==0
    assert capped([100]+[10]*6)==70
    assert capped([10]*7)==70
