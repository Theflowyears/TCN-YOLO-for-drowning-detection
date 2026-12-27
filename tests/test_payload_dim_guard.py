# tests/test_payload_dim_guard.py
"""合并前必须同维：feature_dim 不一致要在 concat 就炸，而不是训练时才形状错。"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from drone_rescue.data.build import concat_payloads


def _payload(feature_dim: int):
    return {
        "features": torch.zeros(2, feature_dim, dtype=torch.float32),
        "mask": torch.ones(1, 2, dtype=torch.bool),
        "frame_y": torch.zeros(2, dtype=torch.long),
        "lengths": torch.tensor([2]),
        "labels": torch.tensor([0]),
        "groups": ["g"],
        "splits": ["train"],
        "track_ids": ["t"],
        "window": 2,
    }


def test_concat_rejects_feature_dim_mismatch():
    with pytest.raises(ValueError, match="feature dimension"):
        concat_payloads([_payload(1288), _payload(8)])


def test_concat_rejects_window_mismatch():
    left, right = _payload(1288), _payload(1288)
    right["window"] = 8
    with pytest.raises(ValueError, match="window sizes"):
        concat_payloads([left, right])
