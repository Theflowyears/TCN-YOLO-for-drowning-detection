"""外观特征（MobileNetV2）与裁剪工具（Task 6 可选路径）。

只在 build_tcn_data --appearance mobilenet 时加载；无外观时训练输入仅含运动学 8 维。
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

FEATURE_DTYPE = torch.float32
_CONTEXT = 0.2
_SIZE = 224


def _letterbox(image: np.ndarray, size: int = _SIZE) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(size / max(height, 1), size / max(width, 1))
    new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    dx, dy = (size - new_w) // 2, (size - new_h) // 2
    canvas[dy:dy + new_h, dx:dx + new_w] = resized
    return canvas


def crop_target(image: np.ndarray, bbox, context: float = _CONTEXT) -> np.ndarray | None:
    """归一化 bbox → letterbox 裁剪；无效框/出界过小返回 None。"""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return None
    cx, cy = (x1 + x2) / 2 * width, (y1 + y2) / 2 * height
    side = max((x2 - x1) * width, (y2 - y1) * height) * (1 + 2 * context)
    if side <= 1:
        return None
    nx1, ny1 = int(cx - side / 2), int(cy - side / 2)
    nx2, ny2 = int(cx + side / 2), int(cy + side / 2)
    nx1, ny1 = max(0, nx1), max(0, ny1)
    nx2, ny2 = min(width, nx2), min(height, ny2)
    if nx2 - nx1 < 2 or ny2 - ny1 < 2:
        return None
    return _letterbox(image[ny1:ny2, nx1:nx2])


class FeatureBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = 1280

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(x)).flatten(1)


def _normalize_batch(images: list[np.ndarray]) -> torch.Tensor:
    array = np.stack(images).astype(np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return torch.from_numpy(array).permute(0, 3, 1, 2)


def crop_key(sample) -> tuple:
    return (
        sample.frame_key,
        *(round(float(value), 6) for value in sample.bbox),
    )


def extract_appearance_lookup(
    windows,
    device: str = "auto",
    batch_size: int = 64,
    context: float = _CONTEXT,
) -> dict[tuple, np.ndarray]:
    """为所有窗口样本抽取外观特征；任何不可读裁剪都报错（禁止零向量填充）。"""
    samples = {}
    for window_item in windows:
        for sample in window_item.samples:
            samples[crop_key(sample)] = sample
    if not samples:
        raise ValueError("no samples to featurize")

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    backbone = FeatureBackbone().to(dev).eval()
    keys = sorted(samples, key=lambda key: (str(samples[key].image_path), key))
    lookup: dict[tuple, np.ndarray] = {}
    last_path = None
    image = None
    with torch.inference_mode():
        for start in range(0, len(keys), batch_size):
            batch_keys = keys[start:start + batch_size]
            crops = []
            for key in batch_keys:
                sample = samples[key]
                if sample.image_path != last_path:
                    image = cv2.imread(str(sample.image_path))
                    if image is None:
                        raise ValueError(f"unreadable image for {sample.frame_key}: {sample.image_path}")
                    last_path = sample.image_path
                crop = crop_target(image, sample.bbox, context)
                if crop is None:
                    raise ValueError(
                        f"degenerate crop for {sample.frame_key} bbox {sample.bbox}"
                    )
                crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            feats = backbone(_normalize_batch(crops).to(dev)).float().cpu().numpy()
            for key, feature in zip(batch_keys, feats, strict=True):
                if not bool(np.any(feature)):
                    raise ValueError(f"zero appearance feature for {key[0]}")
                lookup[key] = feature.astype(np.float32)
    return lookup
