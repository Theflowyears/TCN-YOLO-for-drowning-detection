import sys
from pathlib import Path
from copy import deepcopy
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_mot_concentric import isolated_pairs, filter_rows, check_pairs
from v3_mot_mean import mean_rows


def box(x=.25,w=.5,c=.8,cls=0):
    return dict(box=[x,x,x+w,x+w],c=c,cls=cls)


def test_concentric_order_and_score():
    a,b=box(),box(.34,.32,.4)
    assert list(isolated_pairs([a,b]))==[(0,1)]
    assert list(isolated_pairs([b,a]))==[(1,0)]
    rows=[dict(id=1,detections=[b,a])]
    original=deepcopy(rows)
    assert filter_rows(rows)[0]['detections']==[a]
    d,=mean_rows(rows)[0]['detections']
    assert d['box']==pytest.approx([.295,.295,.705,.705])
    assert d['c']==.8 and rows==original


@pytest.mark.parametrize('extra',[
    [box(.34,.32,.8)],
    [box(.34,.32,.4,1)],
    [box(.34,.32,.4),box(.35,.3,.5)],
    [box(.4,.5,.4)],
    [box(.45,.1,.5)],
])
def test_competition_and_nonmatches(extra):
    assert not list(isolated_pairs([box(),*extra]))


def test_independent_pairing():
    assert list(isolated_pairs([box(.1,.2),box(.14,.12,.4),box(.6,.2),box(.64,.12,.5)]))==[(0,1),(2,3)]


def test_report_lost_localization():
    a,b=box(),box(.34,.32,.4)
    clip=dict(frames=[dict(id=1,people={'a':a['box'],'b':b['box']})])
    old=[dict(id=1,detections=[a,b])]
    stats,changes=check_pairs(clip,old,filter_rows(old))
    assert stats['lost']==1 and stats['different']==1
    assert changes[0]['targets']==['a','b']
