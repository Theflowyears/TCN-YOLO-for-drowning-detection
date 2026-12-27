import numpy as np

from drone_rescue.temporal.motion import MOTION_APPEARANCE_DIM, motion_descriptor, motion_patch


def test_descriptor_preserves_track_motion_and_resets_after_a_gap():
    before = np.zeros((64, 64, 3), dtype=np.uint8)
    before[26:38, 25:37] = 200
    after = np.roll(before, 4, axis=1)
    box = (.25, .25, .75, .75)
    first = motion_patch(before, box)
    second = motion_patch(after, np.asarray(box, dtype=np.float64))

    motion = motion_descriptor(second, first, gap=3)
    fresh = motion_descriptor(second)
    interrupted = motion_descriptor(second, first, gap=13)

    assert motion.shape == (MOTION_APPEARANCE_DIM,)
    assert np.isfinite(motion).all() and motion[-1] == 1
    assert motion[8] > 0
    np.testing.assert_array_equal(fresh, interrupted)
    assert not fresh[8:].any()
