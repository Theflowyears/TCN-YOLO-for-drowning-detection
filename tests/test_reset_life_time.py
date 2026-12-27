from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from reset_life_time import align, intersection, union_seconds


def test_shared_time_is_never_new_supervision():
    row = dict(first=30, last=89, frames=60, label="drown", training=False)
    clip = dict(start=2.2, frames=100, duration_error=.01)
    ev = dict(start=3.2, end=5.2, victim=[{"t":3.2},{"t":5.2}], contact=4.2)
    hydro = dict(start_sec=0,label="distress",events=[ev],clip_id="h")
    result = align(row, clip, hydro, {"h":{"verdict":"good"}})
    assert result["points_in_overlap"] == 1 and result["pre_contact_overlap"] == 1
    assert result["status"] == "drown_contained" and result["assisted"]
    assert not any(result[k] for k in ["blind","training","weak","actor_verified"])
    assert align(dict(row,label="swim"),clip,hydro,{})["status"] == "swim_during_event"
    assert align(row,dict(clip,duration_error=.2),hydro,{})["status"] == "clock_conflict"
    with pytest.raises(ValueError):
        align(dict(row,last=100),clip,hydro,{})


def test_union_and_half_open():
    assert union_seconds([(1,5),(3,7),(3,4),(9,12)]) == 9
    assert intersection(1,4,4,8)==0
    with pytest.raises(ValueError):
        intersection(1,4,9,8)
