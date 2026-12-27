import numpy as np
import pytest

from drone_rescue.inference.joint import predict_tiled
from drone_rescue.tracking.geometry import Detection


@pytest.mark.parametrize(("grid", "count", "origin", "side"), [(2, 4, .4, .6), (3, 9, .6, .4)])
def test_tiling_maps_edge_tile_to_full_frame(grid, count, origin, side):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    def predict(views):
        assert len(views) == count + 1
        assert views[0].shape == frame.shape
        assert all(view.shape[:2] == (round(side * 100), round(side * 100)) for view in views[1:])
        return [[] for _ in range(count)] + [[Detection(0, (.25, .25, .75, .75), .9)]]

    (boxes,) = predict_tiled(predict, [frame], grid=grid)
    assert len(boxes) == 1
    assert boxes[0].bbox == pytest.approx((origin + .25 * side, origin + .25 * side,
                                          origin + .75 * side, origin + .75 * side))
