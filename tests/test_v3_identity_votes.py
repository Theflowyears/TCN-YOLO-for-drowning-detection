from drone_rescue.inference.dual import associate,decide
import pytest


def person(i,key='a',left=.30,risk=.81,ambiguous=False):
    return dict(frame=i,time=i/10,track=key,reason='supported',verified=True,
                confidence=.9,action=risk,risk=risk,box=[left,.1,left+.2,.3],
                valid_steps=16,ambiguous=ambiguous)


def result(a,b,strict=True):
    return decide(associate(a,b,strict_identity=strict),10,20,strict_identity=strict,explain=True)


def red_frames(trace):
    return [e['frame'] for e in trace['events'] if e['level']=='red']


def test_displaced_joint_assignment_cannot_accelerate_red():
    a=[person(i,k,x) for i in range(8) for k,x in [('a',.30),('b',.36)]]
    b=[person(i,k,x) for i in range(8) for k,x in [('u',.30),('v',.24)]]
    assert red_frames(result(a,b,False))==[5,5]
    new=result(a,b)
    assert not red_frames(new)
    assert all(o['match']=='ambiguous' for o in new['observations'] if o['motion_id'])


def test_unique_match_independent_of_track_labels():
    a=[person(i) for i in range(6)]
    assert red_frames(result(a,[person(i,'different') for i in range(6)]))==[5]


def test_local_ambiguity_breaks_solo_votes():
    a=[person(i,risk=.95,ambiguous=i==7) for i in range(16)]
    assert red_frames(result(a,[]))==[15]
    assert result(a,[])['observations'][7]['solo_votes']==0


def test_partner_change_does_not_reset_verified_motion():
    a=[person(i,risk=.95) for i in range(8)]
    b=[person(i,'u' if i<4 else 'v',risk=.1) for i in range(8)]
    assert red_frames(result(a,b))==[7]


def test_video_votes_cannot_transfer_via_motion_track():
    a=[person(i,risk=.1) for i in range(7)]
    b=[person(i,'u' if i<4 else 'v') for i in range(7)]
    assert any(e['track']=='A:a' and e['level']=='yellow' for e in result(a,b,False)['events'])
    assert not any(e['track']=='A:a' for e in result(a,b)['events'])


@pytest.mark.parametrize('side',['motion','semantic'])
def test_rebuild_stability_after_local_ambiguity(side):
    a=[person(i,ambiguous=i==5 and side=='motion') for i in range(12)]
    b=[person(i,'u',ambiguous=i==5 and side=='semantic') for i in range(12)]
    r=result(a,b)
    assert red_frames(r)==[11]
    assert [o['frame'] for o in r['observations'] if o['match']=='stable']==[2,3,4,8,9,10,11]


def test_partner_swap_and_return_require_new_votes():
    a=[person(i) for i in range(11)]
    b=[person(i,'u' if i!=4 else 'v') for i in range(11)]
    assert red_frames(result(a,b))==[10]


def test_semantic_only_cannot_confirm_externally():
    r=result([],[person(i,'u',risk=.99) for i in range(16)])
    assert not red_frames(r)
    assert any(e['level']=='yellow' for e in r['events'])
    assert all(o['review_requested'] for o in r['observations'])


def test_live_handover_uses_last_observation_not_start_and_preserves_red():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from v3_decisions import notify
    a=[person(i,risk=.94) for i in range(6,17)]
    b=[person(i,'u',risk=.94) for i in range(17)]
    trace=result(a,b)
    before=list(trace['events'])
    notify(trace,10,continuous=True)
    assert trace['events']==before
    assert [e['level'] for e in trace['deliveries']]==['yellow','red']
    assert trace['coalesced']==[dict(frame=8,kept='B:u@2',merged='A:a@8')]
    assert [e for e in trace['deliveries'] if e['level']=='red']==[e for e in before if e['level']=='red']


@pytest.mark.parametrize('mutation',['gap','weak','moved','changed','late'])
def test_handover_requires_same_continuous_target(mutation):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from v3_decisions import handovers
    a=[person(i,risk=.1) for i in range(6,17)]
    b=[person(i,'u',risk=.94) for i in range(17)]
    trace=result(a,b)
    assert handovers(trace,10)=={(10,'A:a'):'B:u@2'}
    obs={r['frame']:r for r in trace['observations'] if r['semantic_id']=='u'}
    if mutation=='gap':trace['observations']=[obs[i] for i in [2,8,9,10]]
    if mutation=='weak':obs[9]['valid_semantic']=False
    if mutation=='moved':obs[7]['box']=[.8,.8,.9,.9]
    if mutation=='changed':obs[9]['track']='A:other'
    if mutation=='late':
        for i in range(10,13):obs[i]['level']='tracking'
    assert not handovers(trace,10)
