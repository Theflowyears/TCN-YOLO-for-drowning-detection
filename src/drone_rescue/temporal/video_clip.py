"""Frozen multi-scale Swin3D-T + R2Plus1D-18 video clip encoder, classifier head, and vessel filter."""
from __future__ import annotations

from collections.abc import Iterable
import threading

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models.video import (
    R2Plus1D_18_Weights, Swin3D_T_Weights, r2plus1d_18, swin3d_t,
)

VIDEO_CLIP_PROFILE = "swin3d_r2p1d_ms_v1"
VIDEO_CLIP_DIM = 2048
VIDEO_CLIP_WINDOW = 16
VESSEL_COCO_CLASSES = (4, 8, 37)


def crop_square_rgb(image: np.ndarray, box, *, scale: float, out_size: int) -> np.ndarray | None:
    """Extract a square RGB patch centered on a normalized box using replicate border padding."""
    if image is None or image.size == 0 or out_size < 2:
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    if x2 <= x1 or y2 <= y1:
        return None
    cx, cy = (x1 + x2) * w / 2.0, (y1 + y2) * h / 2.0
    side = max(24.0, max((x2 - x1) * w, (y2 - y1) * h) * float(scale))
    half = side / 2.0
    xs = np.linspace(cx - half, cx + half, out_size, dtype=np.float32)
    ys = np.linspace(cy - half, cy + half, out_size, dtype=np.float32)
    mx, my = np.meshgrid(xs, ys)
    patch = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if patch.ndim == 2:
        return cv2.cvtColor(patch, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)


class Swin3DMultiScaleEncoder(nn.Module):
    """Extract L2-normalized [Swin3D-T(2.2x@160), Swin3D-T(1.65x@112), R2Plus1D-18(2.2x@112)] 2048-d features."""

    def __init__(
        self,
        *,
        swin_weights: Swin3D_T_Weights | None = Swin3D_T_Weights.KINETICS400_V1,
        r2_weights: R2Plus1D_18_Weights | None = R2Plus1D_18_Weights.DEFAULT,
    ) -> None:
        super().__init__()
        self.backbone = swin3d_t(weights=swin_weights).eval()
        self.r2_backbone = r2plus1d_18(weights=r2_weights).eval()
        for model in (self.backbone, self.r2_backbone):
            for param in model.parameters():
                param.requires_grad_(False)
        self._sw_buf: list[torch.Tensor] = []
        self._r2_buf: list[torch.Tensor] = []
        self._encode_lock = threading.Lock()
        self.backbone.head.register_forward_hook(self._capture_sw)
        self.r2_backbone.fc.register_forward_hook(self._capture_r2)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1, 1))
        self.register_buffer("r2_mean", torch.tensor([0.43216, 0.394666, 0.37645], dtype=torch.float32).view(1, 3, 1, 1, 1))
        self.register_buffer("r2_std", torch.tensor([0.22803, 0.22145, 0.216989], dtype=torch.float32).view(1, 3, 1, 1, 1))

    def _capture_sw(self, _module, inp, _out) -> None:
        self._sw_buf.append(inp[0].detach())

    def _capture_r2(self, _module, inp, _out) -> None:
        self._r2_buf.append(inp[0].detach())

    def _encode_stream(
        self,
        model: nn.Module,
        buf: list[torch.Tensor],
        clips_u8: list[np.ndarray],
        mean: torch.Tensor,
        std: torch.Tensor,
        device: torch.device,
        chunk_size: int = 2,
    ) -> torch.Tensor:
        outs = []
        for start in range(0, len(clips_u8), chunk_size):
            arr = np.stack(clips_u8[start:start + chunk_size], axis=0)
            xt = torch.from_numpy(arr).to(device=device, dtype=torch.float32).permute(0, 4, 1, 2, 3) / 255.0
            xt = (xt - mean) / std
            buf.clear()
            try:
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    _ = model(xt)
                emb = buf.pop().float()
            finally:
                buf.clear()
            outs.append(emb / emb.norm(dim=1, keepdim=True).clamp_min(1e-6))
        return torch.cat(outs, dim=0)

    @torch.inference_mode()
    def encode_batch(
        self,
        wide_clips_u8: list[np.ndarray],
        tight_clips_u8: list[np.ndarray],
        r2_wide_clips_u8: list[np.ndarray],
        device: torch.device,
    ) -> torch.Tensor:
        """Encode paired 16-frame multi-scale clip batches into [B, 2048] L2-normalized features."""
        n = len(wide_clips_u8)
        if len(tight_clips_u8) != n or len(r2_wide_clips_u8) != n:
            raise ValueError("mismatched multi-scale clip batch lengths")
        if n == 0:
            return torch.zeros((0, VIDEO_CLIP_DIM), dtype=torch.float32, device=device)
        with self._encode_lock:
            emb_sw_wide = self._encode_stream(self.backbone, self._sw_buf, wide_clips_u8, self.mean, self.std, device)
            emb_sw_tight = self._encode_stream(self.backbone, self._sw_buf, tight_clips_u8, self.mean, self.std, device)
            emb_r2_wide = self._encode_stream(self.r2_backbone, self._r2_buf, r2_wide_clips_u8, self.r2_mean, self.r2_std, device)
        return torch.cat((emb_sw_wide, emb_sw_tight, emb_r2_wide), dim=1).float()


class VideoClipClassifier(nn.Module):
    """Joint linear risk classifier on 2048-d video clip embeddings preserving TCN forward signature."""

    def __init__(self, feature_dim: int = VIDEO_CLIP_DIM) -> None:
        super().__init__()
        if feature_dim != VIDEO_CLIP_DIM:
            raise ValueError(f"expected {VIDEO_CLIP_DIM}-d video clip features, got {feature_dim}")
        self.feature_dim = feature_dim
        self.dilations = (1,)
        self.head = nn.Linear(feature_dim, 1)
        self.register_buffer("logit_bias", torch.zeros(1))
        self.register_buffer("target_norm", torch.zeros(1))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        tn_key = f"{prefix}target_norm"
        if tn_key in missing_keys:
            missing_keys.remove(tn_key)
            self.target_norm.zero_()

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (window_logits [B, 2], frame_logits [B, T, 2]) from last valid embedding."""
        batch, steps, _ = x.shape
        if mask is None:
            mask = torch.ones((batch, steps), dtype=torch.bool, device=x.device)
        idx = (mask.sum(dim=1) - 1).clamp_min(0)
        feat = x[torch.arange(batch, device=x.device), idx]
        if float(self.target_norm.item()) > 0.0:
            norms = feat.norm(dim=-1, keepdim=True)
            scale = torch.where(norms > 1e-6, self.target_norm / norms.clamp_min(1e-6), torch.ones_like(norms))
            feat = feat * scale
        logit = self.head(feat).squeeze(-1) + self.logit_bias
        window_logits = torch.stack((torch.zeros_like(logit), logit), dim=-1)
        frame_logits = window_logits.unsqueeze(1).expand(-1, steps, -1).masked_fill(~mask.unsqueeze(-1), 0.0)
        return window_logits, frame_logits


def filter_vessel_verified(
    boxes: dict,
    verified: set,
    vessel_boxes: Iterable[tuple[float, float, float, float]],
    overlap_threshold: float = 0.45,
) -> set:
    """Remove verified tracks physically overlapping a boat, aircraft, or board."""
    vessels = [tuple(map(float, v)) for v in vessel_boxes]
    if not vessels or not verified:
        return set(verified)
    kept = set()
    for tid in verified:
        box = boxes.get(tid)
        if box is None:
            continue
        x1, y1, x2, y2 = map(float, box)
        area = max(1e-9, (x2 - x1) * (y2 - y1))
        in_vessel = any(
            max(0.0, min(x2, vx2) - max(x1, vx1)) * max(0.0, min(y2, vy2) - max(y1, vy1)) / area >= overlap_threshold
            for vx1, vy1, vx2, vy2 in vessels
        )
        if not in_vessel:
            kept.add(tid)
    return kept
