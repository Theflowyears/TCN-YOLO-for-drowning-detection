"""Multi-target images are decoded once across inference batches."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from drone_rescue.temporal import appearance


def test_targets_in_the_same_image_share_one_decode(monkeypatch):
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    image[:, :40] = (40, 80, 150)
    image[:, 40:] = (100, 20, 60)
    reads = []

    def read(path):
        reads.append(path)
        return image

    class Backbone(torch.nn.Module):
        def forward(self, batch):
            return batch.mean(dim=(2, 3))

    monkeypatch.setattr(appearance.cv2, "imread", read)
    monkeypatch.setattr(appearance, "FeatureBackbone", Backbone)
    path = Path("frame.jpeg")
    left = SimpleNamespace(image_path=path, frame_key="frame", bbox=(0.1, 0.1, 0.4, 0.4))
    right = SimpleNamespace(image_path=path, frame_key="frame", bbox=(0.6, 0.1, 0.9, 0.4))
    lookup = appearance.extract_appearance_lookup(
        [SimpleNamespace(samples=[left, right, left])], device="cpu", batch_size=1,
    )
    assert reads == [str(path)]
    assert set(lookup) == {appearance.crop_key(left), appearance.crop_key(right)}
    assert not np.array_equal(lookup[appearance.crop_key(left)], lookup[appearance.crop_key(right)])
