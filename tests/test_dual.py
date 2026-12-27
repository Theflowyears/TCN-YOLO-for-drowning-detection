import sys
from pathlib import Path
import pytest
from drone_rescue.inference.dual import associate, decide, grid, DualPolicy, fuse

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from prepare_dual import components
from run_dual import join,sources,replay


def stream(p=.9,n=15,x=.1,k='1',valid=16,verified=True,vessel=False):
    return [dict(track=k,frame=i,time=i/10,confidence=.8,verified=verified,reason='supported',
                 box=[x,.1,x+.2,.3],risk=p,action=p,valid_steps=valid,vessel=vessel) for i in range(n)]


def run(a,b):
    return decide(associate(a,b),10,20)['events']


def red(a,b):
    return [r for r in run(a,b) if r['level']=='red']


def test_independent_red():
    a=stream()
    assert red(a,[])[0]['frame']==7
    assert red(a,stream(.05))[0]['reason']=='persistent_motion'
    assert red(a,stream(k='9'))[0]['frame']==5
    assert not red(stream(verified=False),stream())
    assert not red([],stream())
    assert run([],stream())[0]['level']=='yellow'
    assert not red(stream(.1),stream(.999))
    assert not run([],stream(valid=7))


def test_semantic_only_external_cap():
    row=dict(video_sha256='a'*64,start_frame=0,end_frame=20,fps=10,frame_count=20,evidence=stream())
    result=join(None,row,DualPolicy())
    assert any(e['level']=='red' for e in result['semantic_result']['events'])
    assert [e['level'] for e in result['graded']['events']]==['yellow','lost']


def test_ambiguity_and_crossing():
    a=stream(.81)
    b=sorted(stream(k='x')+stream(k='y'),key=lambda r:r['frame'])
    assert not red(a,b)
    assert not red(a,stream(x=.7))
    assert red(a,stream(k='x'))
    assert not red(stream(.81,vessel=True),stream())
    assert red(stream(.95,vessel=True),stream())[0]['frame']==7


def test_reset():
    a=stream()
    assert not red(a[:6]+a[10:],[])
    assert 'lost' in [r['level'] for r in run(a[:5],[])]
    with pytest.raises(ValueError):
        list(associate(a+a,[]))
    with pytest.raises(ValueError):
        decide(associate(a,[]),0,10)


def test_causal_and_tcn_weight():
    a,b=stream(),stream()
    x=decide(associate(a,b),10,20)
    assert [r for r in x['observations'] if r['frame']<7]==decide(associate(a[:7],b[:7]),10,7)['observations']
    assert len(set(grid()))==162
    assert fuse(.9,.1,.7)>.5
    with pytest.raises(ValueError):
        DualPolicy(weight=.3)


@pytest.mark.parametrize("field",['parent_sha256','actor_session','session_id','duplicate_cluster'])
def test_transitive_partition_conflict(field):
    a=dict(group='dvids:921312',split='train',source_sha256='x')
    b=dict(group='dvids:okinawa_watercraft_2024',split='train',source_sha256='y')
    c=dict(group='z',split='blind',source_sha256='z')
    if field=='parent_sha256':
        c[field]='y'
    else:
        b[field]=c[field]='session'
    with pytest.raises(ValueError):
        components([a,b,c])


def test_blind_and_invalid_cache(tmp_path):
    path=tmp_path/'inputs.json'
    path.write_text('[{"video":"v.mp4","events":[]}]')
    with pytest.raises(ValueError,match='label-free'):
        sources(path,True)
    with pytest.raises(ValueError,match='damaged'):
        replay(dict(policy={},motion={},schema_version=2,architecture='independent_motion_video'),
               {'motion':dict(weights='bad')})
    with pytest.raises(ValueError,match='unsynchronized'):
        join(dict(video_sha256='a'),dict(video_sha256='b'),DualPolicy())
