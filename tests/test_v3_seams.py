import sys
from pathlib import Path
import numpy as np
import pytest
from drone_rescue.tracking.geometry import Detection
from drone_rescue.inference.joint import predict_tiled,seam_duplicate

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_red_audit import best_votes,reconstruct


def test_default_keeps_tile_evidence_and_guard_requires_whole():
    frame=np.zeros((100,100,3),np.uint8)
    top=Detection(0,(.1,.2,.3,.55),.9)
    cut=Detection(0,(1/6,0,.5,.4),.6)
    def views(_):return [[top],[],[],[cut],[]]
    assert len(predict_tiled(views,[frame])[0])==2
    assert predict_tiled(views,[frame],guard_seams=True)==[[top]]
    assert len(predict_tiled(lambda _:[[],[],[],[cut],[]],[frame],guard_seams=True)[0])==1


@pytest.mark.parametrize('cls,conf,box',[(1,.9,(.1,.2,.3,.55)),(0,.5,(.1,.2,.3,.55)),
                                        (0,.9,(.2,.3,.4,.45)),(0,.9,(.1,.41,.3,.65))])
def test_keep_different_or_unproven_neighbor(cls,conf,box):
    d=Detection(0,(.1,.4,.3,.64),.6)
    assert not seam_duplicate(d,(False,True,False,False),[Detection(cls,box,conf)])


def test_physical_image_boundary_is_not_a_crop():
    frame=np.zeros((100,100,3),np.uint8)
    def views(_):return [[Detection(0,(0,.05,.3,.4),.9)],[Detection(0,(0,.2,.2,.4),.6)],[],[],[]]
    assert len(predict_tiled(views,[frame],guard_seams=True)[0])==2


def test_votes_do_not_cross_tracks_gaps_or_unaligned_slots():
    seq=[dict(track=str(i%2),time=i/10,ambiguous=False,aligned=True,risk=.95) for i in range(8)]
    assert best_votes(seq,'risk',.85)==4
    seq[2]['aligned']=False
    seq[3]['ambiguous']=True
    assert best_votes(seq,'risk',.85)==3
    assert best_votes(seq,'risk',.85,length=2)==2
    assert best_votes([seq[0],seq[6]],'risk',.85)==1


def test_wrong_detector_discount_fails_replay():
    row=dict(frame=0,track='p',time=0,box=(0,0,.2,.2),surface=[.8,.8],aerial=[.5,.5],confidence=.9,
             verified=True,raised=False,reason='unconfirmed',window=.8,latest=.8,action=.8,risk=0,reliability=0)
    assert reconstruct([row])[0,'p']['instant']==pytest.approx(.8)
    with pytest.raises(ValueError):reconstruct([dict(row,risk=.1)])


def test_seam_small_one_to_one_and_missing():
    from v3_seam_small import hits
    box=(.2,.3,.4,.5)
    assert len(hits([box,box],[box],.3))==1
    assert hits([box],[],.3)==set()
    assert hits([box],[(.8,.8,1,1)],.3)==set()


def test_resume_only_counts_once_and_rejects_conflicting_records():
    from v3_extra_inventory import merge
    row=dict(uid='1',sha256='a',windows=5)
    original=dict(rows=[row])
    assert merge([original,original])=={'1':row}
    for change in [dict(uid='2'),dict(windows=4),dict(sha256='b')]:
        with pytest.raises(ValueError):merge([original,dict(rows=[{**row,**change}])])
