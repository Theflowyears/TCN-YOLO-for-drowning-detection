import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reset_anchored import anchored

def stream(missing):
    a=[.1,.2,.3,.5]
    return dict(times={str(i):i/10 for i in range(16)},
                detector={str(i):[a] for i in range(16)},
                teacher={str(i):[] if i in missing else [a] for i in range(16)},
                pairs={str(i):[] if i in missing else [[0,0]] for i in range(16)})

def test_bracketed_mask():
    seq,=anchored(stream([1,2,3]),'detector')
    assert len(seq)==16 and [x['frame'] for x in seq if x['partner'] is None]==[1,2,3]

def test_lost_support():
    for missing in [[0],[15],[4,5,6,7]]:
        assert not list(anchored(stream(missing),'detector'))

def test_competing_partner():
    r=stream([3])
    r['teacher']['3']=r['detector']['3']*2
    assert not list(anchored(r,'detector'))

def test_primary_missing():
    r=stream([8])
    r['detector']['8']=[]
    assert not list(anchored(r,'detector'))
