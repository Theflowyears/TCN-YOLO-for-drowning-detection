"""Optional recovery logic must not silently amend the frozen K5 tracker."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_track_recovery import RecoveryManager,certain_pairs,Detection
from drone_rescue.tracking.v3 import V3TrackManager


@pytest.mark.parametrize('matrix',[
    [[.1,.1]],[[.1],[.1]],[[.1,.11],[.11,.1]],[[.451]],[[1e5,1e5]],
    [[.04,.13]],[[.001],[.1]]
])
def test_ties_and_weak_edges_deferred(matrix):
    assert certain_pairs(matrix)==[]


def test_global_exclusivity_resolves_competition():
    result=certain_pairs([[.1,.12],[.52,.1]])
    assert [(i,j) for i,j,_ in result]==[(0,0),(1,1)]
    assert all(m>=.10 for _,_,m in result)


def test_invalid_cost_rejected():
    with pytest.raises(ValueError):
        certain_pairs([[float('nan')]])


def test_equal_costs_stay_deferred():
    def box(x):
        return Detection(0,(x,.25,x+.1,.4),.9)
    m=RecoveryManager(10)
    m.update([box(.18),box(.22)],0)
    tracks=m.update([box(.2)],1)
    assert not m.resolved and len(m.unassigned_boxes)==1
    assert all(t.last_index==0 for t in tracks)


def test_recovered_measurement_must_be_strong_and_current():
    def box(x):
        return Detection(0,(x,.25,x+.1,.4),.9)
    for dx in [0,.01,.02,.03,.04,.05,.06,.07]:
        m=RecoveryManager(10)
        m.update([box(.18),box(.23)],0)
        m.update([box(.2),box(.23+dx)],1)
        before=m.active_track_ids()
        m.update([box(.2)],6)
        assert not (before&m.active_track_ids()) and not m.resolved
    assert not hasattr(V3TrackManager(10),'resolved')

