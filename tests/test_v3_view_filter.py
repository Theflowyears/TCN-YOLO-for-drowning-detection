from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_view_filter import screen
from v3_view_controls import profile


def test_view_filter_protects_context_and_centered_closeup():
    whole=[[0.,0.,1.,1.],.9,0]
    tile=[[.4,0.,1.,.6],.95,0]
    vessel=[[.4,0.,1.,.6],.9,1]
    closeup=[[.2,.2,.8,.8],.91,0]
    original=[whole,tile,vessel,closeup]
    assert screen(original)==[vessel,closeup]
    assert len(original)==4


@pytest.mark.parametrize('alternate',[True,False])
def test_localized_removal_can_cost_a_real_person(alternate):
    truth=[[.02,.06,.52,.49]]
    boxes=[[[0,0,.6,.6],.63,0]]
    if alternate:
        boxes.append([truth[0],.19,0])
    counts=profile(boxes,truth)
    assert counts['removed_localized']==counts['removed']==counts['matched']==1
    assert counts['lost']==int(not alternate)


def test_view_filter_does_not_drop_small_person_inside_tile():
    small=[[.2,.25,.24,.32],.082,0]
    assert screen([[[0,0,.6,.6],.6,0],small])==[small]
    assert not screen([])


def test_review_uses_source_frame_and_checks_motion_box():
    from v3_view_evidence import trace
    box=[.1,0,.5,1]
    event=dict(track='A:76',event='A:76@941',frame=980,level='red')
    obs=dict(event,motion_id='76',box=box,motion=.87,verified=True,match='ambiguous',solo_votes=8,fast_votes=0)
    evidence=dict(track='76',frame=980,box=box,surface=[.9,.8],aerial=[.7,.7],reliability=1.)
    graded=dict(events=[event],observations=[dict(obs,event='earlier'),obs,dict(obs,frame=981)])
    result,=trace(graded,[evidence],270)
    assert result['source_frame']==1250 and len(result['trace'])==1
    with pytest.raises(ValueError,match='box mismatch'):
        trace(graded,[dict(evidence,box=[0,0,1,1])],270)
