from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import v3_role_gate as gate
from v3_role_sources import parse
from v3_role_triage import decision,filter_weak


def test_publisher_context_must_match_clip():
    page=b'<meta property="og:url" content="https://www.dvidshub.net/video/123/title"><meta property="og:title" content="Test"><meta property="og:description" content="A &amp; B">'
    assert parse(page,'123')['description']=='A & B'
    with pytest.raises(ValueError):
        parse(page,'12')


@pytest.mark.parametrize('state',['weak_positive','weak_negative'])
def test_reject_weak_votes_on_unrelated_or_competing_subjects(state):
    valid=[dict(state='weak_only',geometry='geometry_only')]
    assert decision(None,state,state,valid)=='weak_diagnostic'
    assert decision('aircraft_or_hoist',state,state,valid)=='aircraft_or_hoist'
    assert decision(None,state,'competing_people',valid)=='scale_disagreement'
    assert decision(None,state,state,[])!='weak_diagnostic'
    assert decision(None,state,state,valid+[dict(state='competition')])!='weak_diagnostic'


def test_weak_filter_rejects_wrong_video_and_unknown_track():
    report=dict(rows=[dict(track='1',source_sha256='good',allow_weak=True),
                      dict(track='2',source_sha256='good',allow_weak=False)])
    keys=[('good','1',3),('other','1',3),('good','2',3),('good','3',3)]
    assert filter_weak(dict.fromkeys(keys,1),report)=={keys[0]:1}


def test_changed_decision_cannot_admit_track(tmp_path,monkeypatch):
    p=tmp_path/'triage.json'
    p.write_text('{"rows":[{"allow_weak":true}]}')
    monkeypatch.setattr(gate,'REPORT',p)
    with pytest.raises(ValueError,match='stale'):
        gate.checked()


@pytest.mark.parametrize('view',['surface','aerial'])
def test_no_automatic_training_before_roles(monkeypatch,view):
    monkeypatch.setattr(gate,'checked',lambda:dict(rows=[dict(view=view,allow_weak=False)]))
    with pytest.raises(ValueError,match='zero eligible'):
        gate.automatic(view)
