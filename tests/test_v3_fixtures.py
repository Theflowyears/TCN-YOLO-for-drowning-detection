import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_fixture_review import classify, FIXTURES, OTHER
from v3_swim2_retrack import summarize


def evidence():
    scores=np.zeros((5,len(FIXTURES+OTHER)))
    scores[:,0]=.05
    return scores,[dict(previous=0,competing=0,ambiguous=False) for _ in range(5)]


def test_all_samples_required_to_isolate():
    scores,ctx=evidence()
    assert classify(scores,ctx)=='quarantine_fixture'
    scores[-1,-1]=.049
    assert classify(scores,ctx)=='unresolved'


@pytest.mark.parametrize('field',['previous','competing','ambiguous'])
def test_never_override_possible_person(field):
    scores,ctx=evidence()
    ctx[2][field]=1
    assert classify(scores,ctx)=='person_evidence_conflict'


def test_incomplete_screen():
    scores,ctx=evidence()
    with pytest.raises(ValueError):
        classify(scores[:4],ctx[:4])
    scores[2,0]=np.nan
    with pytest.raises(ValueError):
        classify(scores,ctx)


def test_swim2_summary_requires_both_branches():
    obs=dict(match='stable',valid_motion=True,valid_semantic=True,box=(0,.6,.2,.8),verified=True)
    trace=dict(observations=[obs,dict(obs,valid_motion=False),dict(obs,match='ambiguous')],events=[])
    report=summarize(dict(graded=trace,frame_count=3))
    assert report['stable']==report['verified']==report['below_center']==1
