from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_surf_person import assess,support

A=(.1,.1,.3,.3)
B=(.5,.1,.7,.3)
WINDOW=dict(frames=list(range(16)),track=1,boxes=[A]*16)


def check(n,other=None):
    people={str(i):[A,B] if i<n else [] for i in range(16)}
    return assess([WINDOW],other or {},people)[0]


def test_person_threshold():
    assert check(12)['supported_window']
    assert not check(11)['supported_window']


def test_duplicate_person_not_unique():
    assert support(A,[A,A]) is None
    assert support(A,[A,B])==0


def test_different_person_on_same_frame():
    row=check(16,{2:B})
    assert row['disagree']==1 and not row['supported_window']


def test_agreement_only_on_shared_times():
    row=check(16,{2:A,16:B})
    assert row['shared']==1 and row['supported_window']


def test_ambiguous_even_with_fifteen_good_frames():
    people={str(i):[A] for i in range(16)}
    people['6']=[A,A]
    row=assess([WINDOW],{},people)[0]
    assert row['supported']==15 and row['ambiguous']==1 and not row['supported_window']


def test_exclude_entire_partial_overlap():
    from v3_surf_inventory import select
    w=check(16)
    counts,kept=select([[],[w]],'a',{('a',3)})
    assert not kept and counts['overlap']==counts['previous_frames']==1
    counts,kept=select([[],[w]],'a',{('b',3)})
    assert kept==[w] and counts['additional']==1


def test_unsupported_not_added_to_inventory():
    from v3_surf_inventory import select
    counts,kept=select([[],[check(8)]],'a',set())
    assert not kept and counts['unsupported']==1


def test_independent_windows_preserve_people_without_inflating_frames(monkeypatch):
    import v3_surf_concurrent as c
    monkeypatch.setattr(c,'window',lambda seq:dict(frames=[r[0] for r in seq]))
    old,new=c.Windows(False),c.Windows(True)
    for i in range(16):
        for arm in (old,new):
            arm.step(i,i/10,{11:(A,None),12:(B,None)})
    assert old.summary()['windows']==1
    assert new.summary()==dict(windows=2,unique_frames=16,concurrent_frames=16,tracks=2)


def test_missing_person_resets_only_own_window(monkeypatch):
    import v3_surf_concurrent as c
    monkeypatch.setattr(c,'window',lambda seq:dict(frames=[r[0] for r in seq]))
    arm=c.Windows(True)
    for i in range(16):
        arm.step(i,i/10,{1:(A,None)} if i==7 else {1:(A,None),2:(B,None)})
    assert [w['track'] for w in arm.windows]==[1]
    arm.step(16,1.6,{2:(B,None)},cut=True)
    assert len(arm.pending[2])==1
