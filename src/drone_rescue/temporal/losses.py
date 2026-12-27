"""EFL + 掩码多任务损失（Task 9，C-8 契约）—— 标准形已预审。

公式（q 为溺水类概率）：

    y=1: -(1-q)**g1 * log(q+eps)**g2
    y=0: -q**g2     * log(1-q+eps)**g1

默认 g1=g2=1、eps=1e-7。**gamma 限正整数**：log 项为负数，负底数的分数次幂产生
NaN；gamma=0 会让 eps**0==1 使损失可为负 —— 0 / 负数 / 小数 / bool 一律 ValueError。

数值锚点（C-8 行为表，已数值验证，tests 对锚）：

    情形        q      y    CE      EFL
    轻松负例   2e-5   0    2e-5    ≈0
    困难负例   0.9    0    2.303   2.072
    轻松正例   0.9    1    0.105   0.0105
    困难正例   0.1    1    2.303   2.072

- 用了 EFL 就**移除**类别加权 CE（双重再加权）；
- 多任务：window 头 + ``frame_weight`` × frame 头；frame 项按 mask 加权平均，
  mask 全 0 时 frame 贡献为 0（不是 NaN）；
- 张量版内部统一 float64 保证锚点精度；torch 延迟导入（脚手架可在无 torch 环境
  收集测试）；纯标量参考实现 ``*_scalar``（stdlib）供测试与口径核对。
"""
from __future__ import annotations

import math

G1 = 1
G2 = 1
EPS = 1e-7
FRAME_WEIGHT = 0.3


def _validate_gamma(g1, g2) -> None:
    for name, g in (("g1", g1), ("g2", g2)):
        if isinstance(g, bool) or not isinstance(g, int) or g <= 0:
            raise ValueError(
                f"{name}={g!r} 必须是正整数：负底数的分数次幂产生 NaN，"
                f"gamma=0 会让 eps**0==1 使损失可为负"
            )


def _check_q(q: float) -> float:
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q={q!r} 必须在 [0,1] 内（溺水类概率）")
    return q


def bce_scalar(q: float, y: int, eps: float = EPS) -> float:
    """普通二值交叉熵（标量参考；仅用于锚点对照，训练里不与 EFL 叠用）。"""
    q = _check_q(q)
    return -math.log(q + eps) if y == 1 else -math.log(1 - q + eps)


def extended_focal_loss_scalar(q: float, y: int, g1: int = G1, g2: int = G2, eps: float = EPS) -> float:
    """EFL 标量参考实现（stdlib math）。"""
    _validate_gamma(g1, g2)
    q = _check_q(q)
    if y == 1:
        return -(1 - q) ** g1 * math.log(q + eps) ** g2
    return -q**g2 * math.log(1 - q + eps) ** g1


def extended_focal_loss(q, y, g1: int = G1, g2: int = G2, eps: float = EPS):
    """EFL 逐元素（torch 张量，无 reduction）；内部 float64。"""
    _validate_gamma(g1, g2)
    try:
        import torch
    except ImportError as exc:  # 延迟导入：无 torch 环境仍可收集测试
        raise ImportError("extended_focal_loss 张量版需要 torch；标量验证用 *_scalar") from exc
    q = torch.as_tensor(q, dtype=torch.float64)
    y = torch.as_tensor(y)
    q = torch.clamp(q, 0.0, 1.0)
    log_q = torch.log(q + eps)
    log_1mq = torch.log(1 - q + eps)
    pos = -(1 - q) ** g1 * log_q**g2
    neg = -q**g2 * log_1mq**g1
    return torch.where(y == 1, pos, neg)


def masked_multi_task_loss(
    window_logits,
    frame_logits,
    mask,
    y_window,
    y_frame,
    frame_weight: float = FRAME_WEIGHT,
    g1: int = G1,
    g2: int = G2,
    eps: float = EPS,
    label_smoothing: float = 0.0,
):
    """window 头 + frame_weight × frame 头；frame 项按 mask 加权平均（全 0 mask → 0）。

    ``label_smoothing`` 与训练协议一致（spec §5.4 保留 0.05）：目标 y 变为
    ``y·(1-s) + 0.5·s``，正负 EFL 项按软标签加权。默认 0 保持 C-8 数值锚点可对。
    """
    _validate_gamma(g1, g2)
    if not 0.0 <= float(label_smoothing) < 1.0:
        raise ValueError(f"label_smoothing 必须在 [0,1) 内，收到 {label_smoothing!r}")
    try:
        import torch
    except ImportError as exc:
        raise ImportError("masked_multi_task_loss 需要 torch") from exc

    def _terms(q):
        log_q = torch.log(q + eps)
        log_1mq = torch.log(1 - q + eps)
        positive = -(1 - q) ** g1 * log_q**g2
        negative = -q**g2 * log_1mq**g1
        return positive, negative

    def _elementwise(q, target):
        positive, negative = _terms(q)
        if label_smoothing > 0:
            smoothed = target.to(torch.float64) * (1 - label_smoothing) + 0.5 * label_smoothing
            return positive * smoothed + negative * (1 - smoothed)
        return torch.where(target == 1, positive, negative)

    q_win = torch.sigmoid(torch.as_tensor(window_logits, dtype=torch.float64))
    win_loss = _elementwise(q_win, torch.as_tensor(y_window)).mean()

    q_frame = torch.sigmoid(torch.as_tensor(frame_logits, dtype=torch.float64))
    frame_elem = _elementwise(q_frame, torch.as_tensor(y_frame))
    m = torch.as_tensor(mask, dtype=torch.float64)
    denom = m.sum()
    if float(denom) > 0.0:
        frame_loss = (frame_elem * m).sum() / denom
    else:
        frame_loss = torch.zeros((), dtype=torch.float64)

    return win_loss + frame_weight * frame_loss
