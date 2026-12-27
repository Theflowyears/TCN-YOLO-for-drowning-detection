from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_mob_ssl import schedule,person_boxes


def box(k):
    return dict(attributes=dict(track_id=k),bbox=[10.,20.,40.,50.])


@pytest.mark.parametrize('fps',[10,23.976,25,29.97,30,60,120])
def test_no_repeated_frames(fps):
    rows=list(schedule([{1:'a',2:'b'}]*round(4*fps),fps,[]))
    assert len(rows)==2
    assert all(k==1 and len(x)==16 for k,x in rows)
    assert [i for _,x in rows for i,b in x]==[round(i*fps/10) for i in range(32)]


def test_missing_in_between_resets():
    rows=[{1:'a'}]*46
    assert len(list(schedule(rows,30,[])))==1
    rows[23]={}
    assert not list(schedule(rows,30,[]))


def test_break_identity():
    assert not list(schedule([{1:1}]*15+[{2:2}]*15,10,[]))


def test_excluded_with_half_second_margin():
    rows=list(schedule([{1:1}]*55,10,[(21,34)]))
    assert [[f for f,b in group] for k,group in rows]==[list(range(16)),list(range(39,55))]


def test_strict_person_boxes():
    rows=[box(0),box(1),box(1),box(None),dict(box(2),iscrowd=True),dict(box(3),attributes=dict(track_id=3,occluded=True)),dict(box(4),bbox=[0,1,0,3])]
    assert person_boxes(rows,100,100)=={0:(.1,.2,.5,.7)}

