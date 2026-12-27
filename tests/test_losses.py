"""Task 9：EFL + 掩码多任务损失（已实现，C-8 契约）。

锁定要点：
- C-8 数值行为表四锚点（CE 与 EFL 双列）；
- gamma 限正整数：0 / 负数 / 小数 / bool → ValueError（标量与张量两侧都校验）；
- 张量版与标量参考实现逐位一致；
- frame 项按 mask 加权平均：全 0 mask 贡献为 0（不是 NaN）；多任务 = window + w×frame。
"""
from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from drone_rescue.temporal.losses import (
    extended_focal_loss,
    extended_focal_loss_scalar,
    bce_scalar,
    masked_multi_task_loss,
)


def test_easy_negative_fl_near_zero():
    """轻松负例：q=2e-5, y=0 → CE≈2e-5，EFL≈0。"""
    assert extended_focal_loss_scalar(2e-5, 0) < 1e-8
    assert bce_scalar(2e-5, 0) == pytest.approx(2e-5, rel=1e-2)


def test_easy_positive_anchor():
    """轻松正例：q=0.9, y=1 → CE 0.105，EFL 0.0105。"""
    assert extended_focal_loss_scalar(0.9, 1) == pytest.approx(0.010536, rel=1e-3)
    assert bce_scalar(0.9, 1) == pytest.approx(0.105361, rel=1e-3)


def test_hard_negative_and_positive_anchors():
    """困难负例/正例：CE 2.303 → EFL 2.072。"""
    assert extended_focal_loss_scalar(0.9, 0) == pytest.approx(2.0723, abs=1e-3)
    assert bce_scalar(0.9, 0) == pytest.approx(2.3026, abs=1e-3)
    assert extended_focal_loss_scalar(0.1, 1) == pytest.approx(2.0723, abs=1e-3)
    assert bce_scalar(0.1, 1) == pytest.approx(2.3026, abs=1e-3)


def test_gamma_must_be_positive_int():
    """gamma=0/负数/小数/bool → ValueError（负底数分数次幂 NaN 防护）。"""
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            extended_focal_loss_scalar(0.9, 1, g2=bad)
        with pytest.raises(ValueError):
            extended_focal_loss_scalar(0.9, 1, g1=bad)
    with pytest.raises(ValueError):
        extended_focal_loss(torch.tensor([0.9]), torch.tensor([1]), g2=0)


def test_tensor_version_matches_scalar():
    """张量版与标量参考实现逐位一致。"""
    q = torch.tensor([2e-5, 0.9, 0.9, 0.1], dtype=torch.float64)
    y = torch.tensor([0, 0, 1, 1])
    got = extended_focal_loss(q, y)
    want = [extended_focal_loss_scalar(float(qq), int(yy)) for qq, yy in zip(q.tolist(), y.tolist())]
    assert torch.allclose(got, torch.tensor(want, dtype=torch.float64))


def test_frame_loss_masked_out_is_zero():
    """全 0 mask 的 frame 损失贡献为 0（不是 NaN），total == window 项。"""
    win = torch.tensor([2.0])
    frame = torch.zeros((1, 4))
    mask = torch.zeros((1, 4))
    total = masked_multi_task_loss(win, frame, mask, torch.tensor([0]), torch.zeros((1, 4)))
    q = torch.sigmoid(win.to(torch.float64))
    expected = extended_focal_loss(q, torch.tensor([0])).mean()
    assert float(total) == pytest.approx(float(expected), rel=1e-9)


def test_masked_multi_task_combines_heads():
    """total = window 项 + frame_weight × mask 加权 frame 项（手算对照）。"""
    win = torch.tensor([2.0])
    frame = torch.tensor([[2.0, -2.0, 0.0, 1.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0, 1.0]])
    total = masked_multi_task_loss(
        win, frame, mask, torch.tensor([1]), torch.tensor([[1, 0, 1, 0]]), frame_weight=0.5
    )
    q_w = torch.sigmoid(win.to(torch.float64))
    q_f = torch.sigmoid(frame.to(torch.float64))
    win_part = float(extended_focal_loss(q_w, torch.tensor([1])).mean())
    frame_elem = extended_focal_loss(q_f, torch.tensor([[1, 0, 1, 0]]))
    frame_part = float((frame_elem * mask.to(torch.float64)).sum() / mask.to(torch.float64).sum())
    assert float(total) == pytest.approx(win_part + 0.5 * frame_part, rel=1e-9)


def test_label_smoothing_interpolates_positive_and_negative_terms():
    """spec §5.4：label_smoothing=0.2, y=1 → target=0.6，EFL = 0.6·pos + 0.4·neg。"""
    q = 0.9
    logit = math.log(q / (1 - q))
    smoothing = 0.2
    total = masked_multi_task_loss(
        torch.tensor([logit]), torch.zeros((1, 1)), torch.ones((1, 1)),
        torch.tensor([1]), torch.zeros((1, 1), dtype=torch.long),
        frame_weight=0.0, label_smoothing=smoothing,
    )
    positive = extended_focal_loss_scalar(q, 1)
    negative = extended_focal_loss_scalar(q, 0)
    expected = (1 - smoothing / 2) * positive + (smoothing / 2) * negative
    assert float(total) == pytest.approx(expected, rel=1e-6)


def test_invalid_label_smoothing_is_rejected():
    for bad in (-0.1, 1.0):
        with pytest.raises(ValueError):
            masked_multi_task_loss(
                torch.tensor([0.0]), torch.zeros((1, 1)), torch.ones((1, 1)),
                torch.tensor([0]), torch.zeros((1, 1)), label_smoothing=bad,
            )
