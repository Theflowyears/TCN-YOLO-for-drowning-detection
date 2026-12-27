from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_dense_review import associate, classify
from v3_dense_windows import window_reason

BOX = [.1,.1,.2,.2]


def test_shared_person_box_cannot_verify_two_targets():
    active=[dict(track_id='a',box=BOX,ambiguous=False)]
    result=associate({'1':BOX,'2':BOX},active,[BOX])
    assert all(x['reason']=='competition' and not x['detection'] for x in result.values())


def test_missing_track_keeps_original_detection_evidence():
    assert associate({'1':BOX},[],[BOX])['1']['reason']=='untracked'
    assert associate({'1':BOX},[],[])['1']['reason']=='no_overlap'


def test_uncertain_measurement_never_credited():
    active=[dict(track_id='a',box=BOX,ambiguous=True)]
    assert associate({'1':BOX},active,[BOX])['1']['reason']=='competition'


def obs(index,tid):
    return dict(reason='matched' if tid else 'no_overlap',frame=index,detection=dict(track_id=tid) if tid else None)


def test_prediction_reused_across_target_segments():
    hits=list(classify({'1':[obs(0,'a')],'2':[obs(1,'a')]},30))
    assert all(r['reason']=='shared_prediction' for r in hits)


@pytest.mark.parametrize('indices,ids,reason',[
    ([1,2,3],'aaa','complete'),([1,2,3],'aab','split_prediction'),
    ([1,2,15],'aaa','interrupted'),([1,2,14],'aaa','complete'),
    ([1,2,3,4],['a',None,'a','a'],'partial'),([1,2],'aa','insufficient')])
def test_classify_tracks(indices,ids,reason):
    result,=classify({'1':[obs(i,t) for i,t in zip(indices,ids,strict=True)]},30)
    assert result['reason']==reason and result['observations']==len(ids)


def test_window_preserves_missing_detection_and_requires_endpoint():
    seq=[obs(3*i,'a' if i!=1 else None) for i in range(15)]
    result=window_reason(seq,30,set(),set())
    assert result['reason']=='geometry_only' and len(result['mask'])==15 and not result['mask'][1]
    seq.append(obs(45,None))
    assert window_reason(seq,30,set(),set())['reason']=='missing_endpoint'


def test_multiple_reasons_do_not_hide_cross_person_risk():
    seq=[obs(0,'a'),obs(3,'b'),obs(6,'b')]
    result=window_reason(seq,30,{'a'},{3})
    assert result['flags']==['registry_overlap','shared_prediction','split']


def test_irregular_slots_do_not_become_dense_observations():
    result=window_reason([obs(i,'a') for i in [0,3,9]],30,set(),set())
    assert result['reason']=='irregular_clock'
