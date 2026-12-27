"""配对分组 bootstrap（Task 15）—— 唯一允许产生「改进」主张的工具。

共享口径（zcode/qoder 双边同一套规则，2026-10-27 夜定版；改动必须在 coop/PROGRESS.md
同步，两边实现保持一致，qoder 原仓库 Task 15 按此实现）：

- 配对：同一 clip 上两个模型的分数成对（scores_a[i] ↔ scores_b[i]），
  逐 clip 差值 delta_i = a_i - b_i（a 相对 b 的改进为正）；
- 分组：groups[i] = clip 所属视频 id（任意可哈希标签）。重采样以**视频（组）为单位**
  有放回抽 n_groups 次；组被抽中几次，其全部 clip 就计几次；统计量 = 该 bootstrap
  样本内 delta 的算术平均（等价于按重采样计数加权的组均值组合）；
- 置信区间：percentile 法，置信水平 1 - alpha（默认 95%）；
- 判定：ci_low > 0 → "improvement"；ci_high < 0 → "regression"；CI 跨 0 →
  一律 "not_proven"（不得写「改进」）；
- 可复现：numpy default_rng(seed)，固定 seed 结果逐位一致；
- 数据规模小，O(n_boot × n_groups) 循环实现，不做向量化优化（resume-notes：
  不敏感处不要优化）。
"""
from __future__ import annotations

import numpy as np


def paired_grouped_bootstrap(
    scores_a,
    scores_b,
    groups,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """返回 {"delta_mean", "ci_low", "ci_high", "verdict", "n_clips", "n_groups"}。

    verdict ∈ {"improvement", "regression", "not_proven"}；CI 跨 0 必为 "not_proven"。
    n_boot 默认 2000（C-12 契约）；配对 delta 保证基线与候选天然在同一份重采样上计算。
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.ndim != 1 or a.size == 0 or a.shape != b.shape:
        raise ValueError("scores_a/scores_b 必须是等长非空一维序列")
    if len(groups) != a.size:
        raise ValueError("groups 长度必须与分数一致")
    if n_boot <= 0 or not (0.0 < alpha < 1.0):
        raise ValueError("n_boot 必须为正，alpha 必须在 (0,1) 内")

    delta = a - b

    labels: dict = {}
    inv = np.empty(a.size, dtype=np.int64)
    for i, g in enumerate(groups):
        inv[i] = labels.setdefault(g, len(labels))
    n_groups = len(labels)

    cluster_members = [np.flatnonzero(inv == c) for c in range(n_groups)]
    cluster_sum = np.array([delta[m].sum() for m in cluster_members])
    cluster_size = np.array([m.size for m in cluster_members], dtype=float)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for k in range(n_boot):
        draw = rng.integers(0, n_groups, size=n_groups)
        counts = np.bincount(draw, minlength=n_groups).astype(float)
        total = float((counts * cluster_size).sum())
        boots[k] = float((counts * cluster_sum).sum() / total) if total > 0 else 0.0

    ci_low, ci_high = (float(x) for x in np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)]))
    if ci_low > 0:
        verdict = "improvement"
    elif ci_high < 0:
        verdict = "regression"
    else:
        verdict = "not_proven"

    return {
        "delta_mean": float(delta.mean()),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "verdict": verdict,
        "n_clips": int(a.size),
        "n_groups": int(n_groups),
    }
