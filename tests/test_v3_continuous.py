from pathlib import Path
from collections import Counter
import sys
import torch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_continuous_audit import validate_pair
from v3_mob_continuous import finish, ARMS, Metrics
from v3_dense_lineage import observations


def pair():
    return dict(ids=['track']*16,reason='paired',boxes=[[0,0,.1,.1]]*16,
                x=torch.zeros(16,32),mask=torch.ones(16,dtype=torch.bool))


def test_late_identity_conflict_excludes_history_in_same_segment_only():
    windows=[dict(segment=i,K5=pair(),K9=pair()) for i in (1,2,2)]
    result=dict(windows=windows,segments=2,counts={k:Counter() for k in ARMS})
    finish(result,{k:Metrics() for k in ARMS},dict(K5=set(),K9={'track'}))
    assert [w['K9']['reason'] for w in windows]==['paired','mixed_person','mixed_person']
    assert all('x' in w['K5'] for w in windows)
    assert 'x' not in windows[-1]['K9']


@pytest.mark.parametrize('field',['ids','boxes','mask','x'])
def test_corruption_of_continuous_pair(field):
    row=pair()
    w=dict(times=[i/10 for i in range(16)],K9=row)
    validate_pair(w,'K9')
    if field=='x':
        row[field][0,0]=float('nan')
    elif field=='mask':
        row[field][0]=False
    else:
        row[field][0]=None
    with pytest.raises(ValueError):
        validate_pair(w,'K9')


def test_lineage_counts_originals_only_once():
    row=dict(source='a',reason='geometry_only',mask=[False,True],frame_ids=[10,13])
    assert observations([row,row,dict(row,source='b'),dict(row,source='c',reason='split')])=={('a',13),('b',13)}

