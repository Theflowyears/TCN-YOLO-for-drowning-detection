from pathlib import Path
import sys
import pytest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_support_clock import LocalizationGate
from v3_surf_compare import runs,similarity

BOX=(.2,.2,.4,.4)


def test_warmup_does_not_create_action_or_review():
    g=LocalizationGate()
    for t in [0.,.1]:
        g.observe(t,BOX,.8)
    assert len(g.history)==0
    first=g.update(.2,BOX,.8,.95,.95,verified=True)
    assert first.risk==0 and first.reason=='unverified_person'
    assert first.action==pytest.approx(.95)
    second=g.update(.3,BOX,.8,.95,.95,verified=True)
    assert second.risk>0 and second.reason=='supported'
    assert len(g.history)==2


def test_gap_discards_both_histories():
    g=LocalizationGate()
    for t in [0.,.1,.2]:
        g.update(t,BOX,.8,.9,.9,verified=True)
    g.observe(.61,BOX,.8)
    g.observe(.71,BOX,.8)
    new=g.update(.81,BOX,.8,.2,.2,verified=True)
    assert new.action==pytest.approx(.2)
    assert new.reason=='unverified_person'


def test_no_support_from_weak_observations():
    g=LocalizationGate()
    g.observe(0.,BOX,.07)
    g.observe(.1,BOX,.07)
    g.update(.2,BOX,.9,.9,.9,verified=True)
    assert g.update(.3,BOX,.9,.9,.9,verified=True).reason=='unconfirmed'


def test_all_overlapping_runs_and_negative_offset():
    assert runs({i:15 for i in range(3,7)},{i:0 for i in range(4)},-3)==[3,4]
    assert runs({i:31 for i in range(3,7)},{i:0 for i in range(4)},-3)==[]


def test_constant_frames_not_high_correlation():
    a=np.zeros((72,128,3),np.uint8)
    assert similarity(a,a)['gray'] is None
    b=np.random.default_rng(11).integers(256,size=a.shape,dtype=np.uint8)
    assert similarity(b,b)['edge']==pytest.approx(1.,abs=1e-5)
    assert similarity(b,b)['mae']==0
