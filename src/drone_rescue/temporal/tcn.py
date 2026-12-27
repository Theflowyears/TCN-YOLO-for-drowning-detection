"""掩码因果 TConv + GroupNorm + 双头 TCN（Task 7/8，C-7 契约）—— 与原仓库
Task 7+8（qoder 的 model.py）同口径移植。

三要点（C-7）：
① 掩码因果卷积：先按掩码门控输入、再左侧补零（补零位永远是「非数据」），每层
   传播掩码；② GroupNorm 替 BatchNorm1d（62 训练窗口 / batch16 / 7 epoch ≈ 28 次
   running-stats 更新，统计量在此规模不可靠且 train/eval 行为分裂）；分组数经
   ``_pick_groups`` 从 [8,4,2,1] 挑第一个整除者；③ masked attention pool（无效位
   logits 置**有限的** -1e30 —— 整行无效时 ``-inf`` 会产出 NaN，有限值退化为
   「对已置零的 x 取均值」= 0）与 masked max。
- **感受野 RF = 29 > T = 16 是 TCN 常规（RF ≥ T），不是缺陷**；要修的是「因果补零
  被归一化与池化当成数据」。默认 dilations [1,2,4]，消融臂 [1,2] 归 Task 23；
- **双头**：``forward(x, mask) -> (window_logits [B,2], frame_logits [B,T,2])``；
  ``masked_attention_pool`` 的 ``attention`` 作为参数传入（单测可不构造整个模型
  验证「无效位不参与加权」；生产调用点固定传 self.attention）；
- CausalGroupNorm 逐时间步归一（T 折进 batch 维）：直接 GroupNorm([B,C,T]) 会让
  同一序列的未来帧进入过去帧统计量（qoder 实测四种组数全部非因果，折 batch 后
  测量为 0）；归一后仍须再乘掩码（仿射 bias 会把全零补零位变成非零常数）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_NEG_INF = -1e30


def _pick_groups(channels: int, target_groups: int = 8) -> int:
    """从 [8,4,2,1]（不超过 target_groups）里挑第一个能整除 channels 的组数。"""
    for candidate in (8, 4, 2, 1):
        if candidate <= target_groups and channels % candidate == 0:
            return candidate
    return 1


class CausalGroupNorm(nn.GroupNorm):
    """按时间步应用的 GroupNorm：把 T 折进 batch 维（[B,C,T] -> [B*T,C,1]）。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, time = x.shape
        folded = x.permute(0, 2, 1).reshape(batch * time, channels, 1)
        normalized = super().forward(folded)
        return normalized.reshape(batch, time, channels).permute(0, 2, 1)


class MaskedCausalConv1d(nn.Module):
    """因果卷积：先按掩码门控输入，再在左侧补零。"""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gated = x * mask.unsqueeze(1).to(x.dtype)
        out = self.conv(F.pad(gated, (self.padding, 0)))
        return out, mask


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float, num_groups: int = 8):
        super().__init__()
        self.conv1 = MaskedCausalConv1d(channels, channels, kernel_size, dilation)
        self.conv2 = MaskedCausalConv1d(channels, channels, kernel_size, dilation)
        self.norm1 = CausalGroupNorm(num_groups, channels)
        self.norm2 = CausalGroupNorm(num_groups, channels)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = x
        x, mask = self.conv1(x, mask)
        x = self.dropout(self.activation(self._normalize(x, mask, self.norm1)))
        x, mask = self.conv2(x, mask)
        x = self.dropout(self.activation(self._normalize(x, mask, self.norm2)))
        return (x + residual) * mask.unsqueeze(1).to(x.dtype), mask

    @staticmethod
    def _normalize(x: torch.Tensor, mask: torch.Tensor, norm: nn.GroupNorm) -> torch.Tensor:
        # 归一后必须再乘掩码：仿射 bias 会让全零补零位变成非零常数，污染有效位。
        return norm(x) * mask.unsqueeze(1).to(x.dtype)


def masked_attention_pool(x: torch.Tensor, mask: torch.Tensor, attention: nn.Linear) -> torch.Tensor:
    """x: [B,T,H], mask: [B,T], attention: Linear(H,1) -> [B,H]。

    无效位 logits 置有限 _NEG_INF 后 softmax 权重下溢为 0；整行无效退化为 0。
    """
    logits = attention(x).squeeze(-1).masked_fill(~mask, _NEG_INF)
    weights = torch.softmax(logits, dim=1).unsqueeze(-1)
    return (x * weights).sum(dim=1)


def masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """x: [B,T,H], mask: [B,T] -> [B,H]；无效位置 -inf 再 max，全行无效归零。"""
    filled = x.masked_fill(~mask.unsqueeze(-1), float("-inf"))
    return torch.nan_to_num(filled.max(dim=1).values, neginf=0.0)


class TCNClassifier(nn.Module):
    """双头掩码 TCN；forward(x, mask) -> (window_logits, frame_logits)。

    （脚手架时期的 MaskedTCN 名称保留为别名。）
    """

    def __init__(
        self,
        feature_dim: int = 1280,
        hidden_dim: int = 128,
        layers: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.35,
        num_classes: int = 2,
        dilations=None,
        groups_target: int = 8,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        # 默认 [1,2,4]（C-7：3 残差块×2 层 k=3 → RF=29 > T=16 可接受）；消融 [1,2] 归 Task 23。
        self.dilations = tuple(dilations) if dilations else tuple(2**index for index in range(layers))
        self.layers = len(self.dilations)
        groups = _pick_groups(hidden_dim, groups_target)
        self.input_norm = nn.LayerNorm(feature_dim)
        self.projection = nn.Conv1d(feature_dim, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [TemporalBlock(hidden_dim, kernel_size, d, dropout, groups) for d in self.dilations]
        )
        self.attention = nn.Linear(hidden_dim, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.frame_head = nn.Linear(hidden_dim, num_classes)

    def encode(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        """Return the contextualized frame sequence and propagated validity mask."""
        if mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        x = self.input_norm(x)
        x = self.projection(x.transpose(1, 2))
        for block in self.blocks:
            x, mask = block(x, mask)
        return x.transpose(1, 2), mask

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        """Return window and frame logits for a possibly padded feature sequence."""
        sequence, mask = self.encode(x, mask)
        attended = masked_attention_pool(sequence, mask, self.attention)
        maximum = masked_max(sequence, mask)
        window_logits = self.head(torch.cat([attended, maximum], dim=1))
        frame_logits = self.frame_head(sequence)
        # 无效位置零：下游误用无效位也不产生梯度。
        frame_logits = frame_logits.masked_fill(~mask.unsqueeze(-1), 0.0)
        return window_logits, frame_logits


# 脚手架时期的名称别名（docstring 契约：双头签名不得改）。
MaskedTCN = TCNClassifier


class WaterMotionTCN(TCNClassifier):
    """Remove absolute location and intensity from the motion specialist."""

    def encode(self, x, mask=None):
        if x.shape[-1] not in (32, 108):
            raise ValueError("expected local flow (32) or multimodal (108) features")
        relative = x.clone()
        relative[..., 2] = x[..., 2] - x[..., 3]
        relative[..., 3] = 0.
        relative[..., 30] = 0.
        # A frame gap is already encoded at 1/12 scale in the motion descriptor.
        relative[..., 31] = x[..., 31].clamp(0, 12) / 12.
        return super().encode(relative, mask)


class WaterMotionKinTCN(WaterMotionTCN):
    """Causal relative-water encoder injecting cumulative displacement & path straightness."""

    def _kin_features(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        if x.shape[-1] not in (32, 108):
            raise ValueError("expected local flow (32) or multimodal (108) features")
        m = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device) if mask is None else mask
        gap = x[..., 31].clamp(0, 12)
        sdx = x[..., 24] * gap * m.to(x.dtype)
        sdy = x[..., 25] * gap * m.to(x.dtype)
        net_d = torch.hypot(torch.cumsum(sdx, dim=1), torch.cumsum(sdy, dim=1))
        path_l = torch.cumsum(torch.hypot(sdx, sdy), dim=1)
        relative = x.clone()
        relative[..., 2] = x[..., 2] - x[..., 3]
        relative[..., 3] = torch.log1p(net_d * 20.0) / 3.0
        relative[..., 30] = net_d / (path_l + 0.01)
        relative[..., 31] = gap / 12.0
        return relative, m

    def encode(self, x, mask=None):
        relative, m = self._kin_features(x, mask)
        return TCNClassifier.encode(self, relative, m)


class WaterMotionStdKinTCN(WaterMotionKinTCN):
    """Standardized causal relative-water encoder with direct pooled linear residual."""

    def __init__(
        self,
        feature_dim: int = 32,
        hidden_dim: int = 128,
        layers: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.35,
        num_classes: int = 2,
        dilations: tuple[int, ...] | None = None,
    ):
        super().__init__(
            feature_dim=feature_dim, hidden_dim=hidden_dim, layers=layers,
            kernel_size=kernel_size, dropout=dropout, num_classes=num_classes, dilations=dilations,
        )
        self.register_buffer("feat_mean", torch.zeros(feature_dim))
        self.register_buffer("feat_std", torch.ones(feature_dim))
        self.mean_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_dim, num_classes))
        self.frame_skip = nn.Linear(feature_dim, num_classes)

    def fit_feature_norm(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Fit per-channel standardization statistics strictly from training frames."""
        with torch.no_grad():
            rel, m = self._kin_features(x, mask)
            valid = rel[m]
            if valid.numel() == 0:
                return
            mean = valid.mean(0).to(dtype=self.feat_mean.dtype, device=self.feat_mean.device)
            std = valid.std(0, unbiased=False).clamp_min(1e-4).to(dtype=self.feat_std.dtype, device=self.feat_std.device)
            self.feat_mean.copy_(mean)
            self.feat_std.copy_(std)

    def _standardize(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        rel, m = self._kin_features(x, mask)
        normed = ((rel - self.feat_mean) / self.feat_std.clamp_min(1e-4)).clamp(-6.0, 6.0)
        return normed, m

    def _encode_normed(self, normed: torch.Tensor, mask: torch.Tensor):
        seq = self.projection(normed.transpose(1, 2))
        for block in self.blocks:
            seq, mask = block(seq, mask)
        return seq.transpose(1, 2), mask

    def encode(self, x, mask=None):
        normed, m = self._standardize(x, mask)
        return self._encode_normed(normed, m)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        normed, m = self._standardize(x, mask)
        sequence, m = self._encode_normed(normed, m)
        w = m.unsqueeze(-1).to(normed.dtype)
        pooled_mean = (normed * w).sum(1) / w.sum(1).clamp_min(1.0)
        attended = masked_attention_pool(sequence, m, self.attention)
        maximum = masked_max(sequence, m)
        window_logits = self.mean_head(pooled_mean) + self.head(torch.cat([attended, maximum], dim=1))
        frame_logits = (self.frame_head(sequence) + self.frame_skip(normed)).masked_fill(~m.unsqueeze(-1), 0.0)
        return window_logits, frame_logits


class MotionEnsemble(nn.Module):
    """Average matching raw logits before temperature scaling, separately for both heads."""

    def __init__(self, members):
        super().__init__()
        if not 2 <= len(members) <= 5:
            raise ValueError("expected two to five compatible motion networks")
        self.members = nn.ModuleList(members)

    def forward(self, x, mask=None):
        window, steps = zip(*(model(x, mask) for model in self.members))
        return torch.stack(window).mean(0), torch.stack(steps).mean(0)


def load_tcn_checkpoint(path, device="cpu"):
    """加载训练产出的 checkpoint；旧结构缺 dilations 时报清晰错误（Task 16）。"""
    import torch

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("checkpoint must be a mapping containing 'state_dict'")
    if "dilations" not in checkpoint:
        raise ValueError(
            "checkpoint lacks 'dilations': this is a pre-rewrite (BN/单头/无 mask) "
            "checkpoint and cannot be loaded by the masked dual-head model"
        )
    architecture = checkpoint.get("motion_transform")
    if architecture == "swin3d_r2p1d_ms_v1":
        from drone_rescue.temporal.video_clip import VideoClipClassifier

        model = VideoClipClassifier(feature_dim=int(checkpoint.get("feature_dim", 2048)))
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()
        return model, checkpoint
    if architecture not in (None, "relative_water", "relative_water_kin", "relative_water_kin_std"):
        raise ValueError("unknown motion transform")
    model_cls = {
        None: TCNClassifier,
        "relative_water": WaterMotionTCN,
        "relative_water_kin": WaterMotionKinTCN,
        "relative_water_kin_std": WaterMotionStdKinTCN,
    }[architecture]
    params = dict(
        feature_dim=int(checkpoint["feature_dim"]),
        hidden_dim=int(checkpoint.get("hidden_dim", 128)),
        layers=int(checkpoint.get("layers", len(checkpoint["dilations"]))),
        kernel_size=int(checkpoint.get("kernel_size", 3)),
        dropout=float(checkpoint.get("dropout", 0.35)),
        num_classes=int(checkpoint.get("num_classes", 2)),
        dilations=tuple(checkpoint["dilations"]),
    )
    count = checkpoint.get("ensemble_size", 1)
    if type(count) is not int or not 1 <= count <= 5:
        raise ValueError("invalid motion ensemble size")
    if count == 1:
        model = model_cls(**params)
    else:
        if len(checkpoint.get("member_sha256", [])) != count:
            raise ValueError("missing ensemble provenance")
        model = MotionEnsemble([model_cls(**params) for _ in range(count)])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint
