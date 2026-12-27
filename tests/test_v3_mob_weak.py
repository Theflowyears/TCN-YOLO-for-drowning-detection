from pathlib import Path
import sys
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_mob_weak import WeakStartManager, Detection
from v3_mob_shift import pack_online, failure, heads
from drone_rescue.temporal.tcn import WaterMotionKinTCN

D=Detection(0,(.4,.4,.42,.43),.11)


def test_bootstrap_never_backdates_track_or_changes_confidence():
    m=WeakStartManager(30)
    for f in (0,3):
        assert m.update([],f,low_confidence=[D])==[]
    t,=m.update([],6,low_confidence=[D])
    assert t.hits==1 and t.last_index==6 and t.last_confidence==D.confidence
    for f in (9,12):
        same,=m.update([],f,low_confidence=[D])
        assert same.track_id==t.track_id and same.last_index==f
    assert t.hits==3 and not m.supported


@pytest.mark.parametrize('other',[[],[D,D],[Detection(0,(.4,.4,.46,.49),.1)],
                          [Detection(0,(.407,.4,.427,.43),.1)]])
def test_drop_ambiguous_or_unstable_support(other):
    m=WeakStartManager(30)
    for f,candidates in enumerate(([D],other,[D],[D])):
        assert not m.update([],3*f,low_confidence=candidates)


def test_timestamp_breaks_support_even_when_frame_ids_are_close():
    m=WeakStartManager(30)
    for f,t in enumerate((0,.1,.39,.49)):
        assert not m.update([],f,low_confidence=[D],timestamp=t)


def test_strong_box_wins_competition():
    m=WeakStartManager(30)
    m.update([],0,low_confidence=[D])
    m.update([],3,low_confidence=[D])
    t,=m.update([Detection(0,D.bbox,.95)],6,low_confidence=[D])
    assert not m.supported and t.last_confidence==.95


def test_masked_heads_invariant_to_leading_padding():
    x=torch.randn(2,16,32)
    mask=torch.ones(2,16,dtype=torch.bool)
    mask[0,:5]=False
    mask[:,7]=False
    x[~mask]=0
    model=WaterMotionKinTCN(feature_dim=32,hidden_dim=24,layers=2,dilations=(1,2)).eval()
    z,m=pack_online(x,mask)
    assert not m[0,2] and not m[0,11:].any() and m[0,10]
    torch.testing.assert_close(heads(model,1,x,mask),heads(model,1,z,m),atol=1e-5,rtol=0)


@pytest.mark.parametrize('value,expected',[(0.,'no_overlap'),(.17,'weak_only'),(.18,'unassigned_or_ambiguous')])
def test_missed_reason(value,expected):
    assert failure(dict(raw=[0,value],K5=dict(reason='missed')),'K5')==expected
