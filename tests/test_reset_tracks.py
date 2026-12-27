import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reset_tracks import chains

def lengths(n):
    boxes={str(i):[[0,0,.4,.4]]*k for i,k in enumerate(n)}
    return sorted(len(c) for c in chains(dict(teacher=boxes,detector=boxes,pairs={f:[(j,j) for j in range(len(seq))] for f,seq in boxes.items()})))

def test_break_on_miss():
    assert lengths([1,1,0,1,1])==[2,2]

def test_competing_tracks():
    assert lengths([1,1,2,1,1])==[1,1,2,2]
    assert lengths([1]*16)==[16]
