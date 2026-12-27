import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_mob_bridge import BridgeManager, Detection


def person(x=.3,conf=.1):
    return Detection(0,(x,.4,x+.1,.5),conf)


def test_isolated_second_hit_uses_current_box_without_birth():
    t=BridgeManager(30)
    assert not t.update([],0,low_confidence=[person()])
    old=t.update([person(conf=.8)],3)[0]
    hit,=t.update([],6,low_confidence=[person(.31)])
    assert hit is old and hit.hits==2 and hit.last_index==6
    assert hit.last_confidence==.1 and hit.bbox==person(.31).bbox
    assert t.bridges==[old.track_id]


@pytest.mark.parametrize('delay,weak',[(7,[person()]),(3,[person(),person(.31)]),(3,[person(.35)])])
def test_no_bridge_when_stale_competing_or_shifted(delay,weak):
    t=BridgeManager(30)
    t.update([person(conf=.8)],0)
    old,=t.update([],delay,low_confidence=weak)
    assert not t.bridges and old.hits==1


def test_two_competing_tracks_cannot_borrow_one_weak_box():
    t=BridgeManager(30)
    t.update([person(conf=.8),person(.34,.7)],0)
    assert all(a.hits==1 for a in t.update([],3,low_confidence=[person(.32)]))
    assert not t.bridges


def test_never_reassign_strong_observation():
    t=BridgeManager(30)
    t.update([person(conf=.8)],0)
    track,=t.update([person(.31,.9)],3,low_confidence=[person()])
    assert not t.bridges and track.last_confidence==.9 and track.hits==2
