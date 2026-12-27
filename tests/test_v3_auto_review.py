import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_auto_review import verdict


@pytest.mark.parametrize('role,votes,expected',[
    ('auto_drill_active',[0,1,0,6,6],'weak_positive'),
    ('auto_drill_active',[0,1,0,3,6],'role_conflict'),
    ('control_swim',[2,4,2,2,4],'weak_negative'),
    ('control_swim',[2,2,2,0,2],'role_conflict'),
    ('control_rescuer',[3,3,3,6,6],'weak_negative'),
    ('control',[0,0,0,0,0],'unspecified_behavior'),
    ('control_swim',[6,6,6,2,2],'weak_role_evidence')])
def test_role(role,votes,expected):
    track=dict(proposed_role=role)
    obs=[dict(choice=i,competing=1) for i in votes]
    assert verdict(track,obs,False)==expected
    assert verdict(track,obs,True)=='identity_conflict'
    assert verdict(track,obs[:2],False)=='weak_person_evidence'
    obs[0]['competing']=2
    assert verdict(track,obs,False)=='competing_people'
