from pathlib import Path
import sys
import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_mob_attribution import marginal
from drone_rescue.temporal.anchored import anchored_descriptor
from drone_rescue.temporal.motion import motion_descriptor,motion_patch


def test_static_scene_crop_scale_change_is_not_movement():
    frame=np.random.default_rng(22).integers(0,255,(240,320,3),dtype=np.uint8)
    b=(.4,.35,.6,.65)
    prev=(.42,.38,.58,.62)
    base=motion_descriptor(motion_patch(frame,b),motion_patch(frame,prev))
    anchored=anchored_descriptor(frame,b,frame)
    np.testing.assert_array_equal(base[:8],anchored[:8])
    assert anchored[8]<.01 and anchored[8]<base[8]*.1


def test_real_local_motion_remains_visible_and_gap_resets():
    im=np.zeros((144,144,3),dtype=np.uint8)
    im[50:94,50:94]=np.random.default_rng(42).integers(0,255,(44,44,3),dtype=np.uint8)
    moved=np.roll(im,5,axis=0)
    box=(.31,.31,.69,.69)
    v=anchored_descriptor(moved,box,im,3)
    assert v[8]>.1 and v[-1]==1
    assert not anchored_descriptor(moved,box,im,13)[8:].any()
    assert not anchored_descriptor(moved,box)[8:].any()
    with pytest.raises(ValueError,match='geometry'):
        anchored_descriptor(moved,box,im[:140])


def test_marginal_attribution_splits_interaction_equally():
    d=torch.tensor([0.,0.,0.,.24,0.,0.,0.,.24])[:,None]
    out=marginal(d)
    assert out['appearance'].item()==pytest.approx(.12)
    assert out['local_flow'].item()==pytest.approx(.12)
    assert out['box_motion'].item()==pytest.approx(0.)
