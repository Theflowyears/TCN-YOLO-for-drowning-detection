from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_clean_disposition import decide, geometric_overlap


@pytest.mark.parametrize('fixture,expected',[
    ('quarantine_fixture','reject_fixture'),('unresolved','unresolved_control'),
    ('person_evidence_conflict','unresolved_control'),(None,'weak_only')])
def test_geometry_does_not_approve_label(fixture,expected):
    assert decide({'reason':'geometry_only'},fixture,'weak_positive')==expected


def test_split_is_never_usable():
    assert decide({'reason':'split'},None,'weak_negative')=='split'


def test_both_boxes_must_hit_same_fixture_at_same_frame():
    a=[.1,.1,.2,.2]
    b=[.8,.8,.9,.9]
    row=dict(frame=1,match='stable',valid_motion=True,valid_semantic=True,verified=False,box=a,partner_box=a)
    counts=geometric_overlap([row,dict(row,partner_box=b),dict(row,frame=2),dict(row,match='ambiguous')],{1:[a,b]})
    assert counts==dict(stable=3,comparable=2,both_on_fixture=1,person_supported=0)
