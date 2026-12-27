from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_select import rank,coverage,select,metrics


def cases():
    frames=7300
    return [dict(group=str(i),video_sha256=str(i),fps=10,start_frame=0,end_frame=frames,frame_count=frames,
                 events=[[0,10],[20,30],[40,50]],event_ids=['1','2','3'],event_targets=[[[0,[0,0,1,1]]]]*3,
                 graded=dict(observations=[],events=[])) for i in range(10)]


def test_budget_and_holdout():
    result=select([(r,[]) for r in cases()])
    assert len(result['trials'])==162
    assert len(result['heldout'])==10
    assert all(f['heldout']['red']['events']==3 for f in result['heldout'])
    assert result['coverage']==dict(events=30,positive_groups=10,background_seconds=7270)


@pytest.mark.parametrize('kind',['groups','events','repeat','overlap','background'])
def test_development_minimum(kind):
    rows=cases()
    if kind=='groups':rows[1]['group']=rows[0]['group'];rows[1]['event_ids']=['4','5','6']
    if kind=='repeat':rows[0]['event_ids'][1]='1'
    if kind=='events':
        for k in ('events','event_ids','event_targets'):rows[1][k].pop()
    if kind=='overlap':rows.append(dict(rows[0],event_ids=['4','5','6']))
    if kind=='background':rows[2]['fps']=30
    with pytest.raises(ValueError):coverage(rows)


@pytest.mark.parametrize('field',['false_per_minute','duplicate','wrong_target'])
def test_red_budget_wins_over_hits(field):
    m=metrics(cases())
    r=dict(m['red'],hits=30)
    r[field]=1
    assert rank(dict(m,red=r),m) is None


def test_paired_delay_tie_break():
    m=metrics(cases())
    m['red'].update(hits=1,matched_indices={1:2.})
    other=dict(m,red=dict(m['red'],matched_indices={1:1.}))
    assert rank(other,m)>rank(m,m)


def test_model_provenance_includes_both_independent_systems():
    from v3_select import verify_cards
    cfg={'training_cards':{}}
    for branch in ('motion','semantic'):
        cfg[branch]={}
        for name in ('detector','temporal','aerial'):
            h=branch+name
            cfg[branch][name]=dict(sha256=h)
            cfg['training_cards'][h]=dict(weights_sha256=h,partition_sha256='split',diagnostic_only=False,reviewed=True)
    verify_cards(cfg,'split')
    with pytest.raises(ValueError):verify_cards(cfg,'wrong')
    cfg['training_cards']['semantictemporal']['diagnostic_only']=True
    with pytest.raises(ValueError):verify_cards(cfg,'split')


def test_repeat_cannot_hide_behind_case_or_whitespace():
    rows=cases()
    rows[0]['event_ids']=['foo',' FoO ','bar']
    with pytest.raises(ValueError):coverage(rows)
