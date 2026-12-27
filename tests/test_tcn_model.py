"""Task 7/8：掩码 TCN 双头模型（已实现，与原仓库 Task 7+8 同口径）。

锁定要点：
- forward(x, mask) -> (window_logits [B,2], frame_logits [B,T,2])；mask=None 全有效；
- GroupNorm 而非 BatchNorm1d；_pick_groups 从 [8,4,2,1] 挑整除；
- 掩码因果性：**后缀帧置无效不改变前缀位置的 frame_logits**（未来不泄漏；
  window 头是整窗聚合，掩掉后缀帧后合法地变化，不在断言之列）；
- masked_attention_pool 收 attention 参数：无效位不参与加权、全无效行退化为 0；
- 无效位 frame_logits 置零。
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from drone_rescue.temporal.tcn import (
    TCNClassifier,
    _pick_groups,
    masked_attention_pool,
)


def test_dual_head_forward_signature():
    """forward(x, mask) 返回 (window_logits, frame_logits)；mask=None 等价全有效。"""
    torch.manual_seed(0)
    model = TCNClassifier(feature_dim=32, hidden_dim=16)
    model.eval()
    x = torch.randn(2, 16, 32)
    mask = torch.ones(2, 16, dtype=torch.bool)
    with torch.no_grad():
        w, f = model(x, mask)
        w_none, f_none = model(x)
    assert w.shape == (2, 2) and f.shape == (2, 16, 2)
    assert torch.allclose(w, w_none, atol=1e-6)
    assert torch.allclose(f, f_none, atol=1e-6)


def test_group_norm_not_batch_norm():
    """归一化是 GroupNorm（CausalGroupNorm）；BatchNorm1d 不得出现；_pick_groups 整除。"""
    model = TCNClassifier(feature_dim=32, hidden_dim=16)
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules())
    assert any(isinstance(m, torch.nn.GroupNorm) for m in model.modules())
    assert _pick_groups(128) == 8
    assert _pick_groups(12) == 4
    assert _pick_groups(6) == 2
    assert _pick_groups(1) == 1
    assert _pick_groups(7) == 1


def test_masked_causality_no_future_leak():
    """后缀帧置无效 → 前缀 frame_logits 不变（因果 + 掩码不泄漏，缺陷 3/6）。"""
    torch.manual_seed(0)
    model = TCNClassifier(feature_dim=32, hidden_dim=16)
    model.eval()
    x = torch.randn(2, 16, 32)
    mask = torch.ones(2, 16, dtype=torch.bool)
    with torch.no_grad():
        _, f1 = model(x, mask)

    x2 = x.clone()
    x2[:, 8:] = torch.randn_like(x2[:, 8:])
    mask2 = mask.clone()
    mask2[:, 8:] = False
    with torch.no_grad():
        _, f2 = model(x2, mask2)

    assert torch.allclose(f1[:, :8], f2[:, :8], atol=1e-6)
    # 无效位的 frame_logits 置零
    assert torch.all(f2[:, 8:] == 0)


def test_masked_attention_pool_takes_attention_param():
    """attention 作为参数：无效位不参与加权；全无效行退化为 0（有限 -1e30）。"""
    torch.manual_seed(1)
    B, T, H = 2, 6, 8
    x = torch.randn(B, T, H)
    mask = torch.tensor([[True] * 4 + [False] * 2, [True] * 6])
    attn = torch.nn.Linear(H, 1)
    pooled = masked_attention_pool(x, mask, attn)
    assert pooled.shape == (B, H)

    x2 = x.clone()
    x2[0, 4:] = 1e3  # 无效位改成任意值，结果必须不变
    pooled2 = masked_attention_pool(x2, mask, attn)
    assert torch.allclose(pooled[0], pooled2[0], atol=1e-5)

    m3 = torch.zeros(1, T, dtype=torch.bool)
    # 「全无效行退化为 0」的前提是 x 已被上游（TemporalBlock 输出）掩码置零 —— 镜像模型流
    x_pre = x[:1] * m3.unsqueeze(-1).to(x.dtype)
    pooled3 = masked_attention_pool(x_pre, m3, attn)
    assert torch.allclose(pooled3, torch.zeros(1, H), atol=1e-6)
