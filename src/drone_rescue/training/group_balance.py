"""Group-balanced sampling, inverse-frequency weighting, and stratified group K-fold helpers."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np


def select_balanced_indices(
    groups: Sequence[str],
    roles: Sequence[str],
    order_keys: Sequence[Any] | None = None,
    *,
    cap_per_group: int = 40,
) -> list[int]:
    """Cap over-represented groups while protecting minority roles and temporal coverage.

    For groups with count <= cap_per_group, every index is kept.
    For groups with count > cap_per_group, quota is allocated stratified by role:
    minority roles are kept in full first whenever possible, and the majority role
    is evenly subsampled over sorted ``order_keys`` via ``np.linspace``.
    """
    n = len(groups)
    if len(roles) != n:
        raise ValueError("groups and roles must have identical length")
    if order_keys is not None and len(order_keys) != n:
        raise ValueError("order_keys must match groups length")
    if cap_per_group <= 0:
        raise ValueError("cap_per_group must be positive")

    by_group: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        by_group[str(g)].append(idx)

    selected: list[int] = []
    for g in sorted(by_group):
        idxs = by_group[g]
        if len(idxs) <= cap_per_group:
            selected.extend(idxs)
            continue

        by_role: dict[str, list[int]] = defaultdict(list)
        for i in idxs:
            by_role[str(roles[i])].append(i)
        # Sort each role's indices temporally / deterministically
        for r in by_role:
            if order_keys is not None:
                by_role[r].sort(key=lambda i: (order_keys[i], i))
            else:
                by_role[r].sort()

        # Allocate quota starting from smallest role upwards (protects minority roles)
        role_order = sorted(by_role.keys(), key=lambda r: (len(by_role[r]), r))
        remaining_quota = int(cap_per_group)
        remaining_roles = len(role_order)
        for r in role_order:
            r_idxs = by_role[r]
            fair_share = max(1, remaining_quota // remaining_roles) if remaining_roles > 0 else 0
            if len(r_idxs) <= fair_share:
                selected.extend(r_idxs)
                remaining_quota -= len(r_idxs)
            else:
                take = min(len(r_idxs), remaining_quota if remaining_roles == 1 else fair_share)
                if take == 1:
                    selected.append(r_idxs[len(r_idxs) // 2])
                elif take > 1:
                    pos = np.linspace(0, len(r_idxs) - 1, take)
                    chosen_pos = sorted({int(round(p)) for p in pos})
                    # Top up if rounding collided
                    if len(chosen_pos) < take:
                        seen = set(chosen_pos)
                        for p in range(len(r_idxs)):
                            if p not in seen:
                                chosen_pos.append(p)
                                seen.add(p)
                                if len(chosen_pos) == take:
                                    break
                        chosen_pos.sort()
                    selected.extend(r_idxs[p] for p in chosen_pos)
                remaining_quota -= take
            remaining_roles -= 1

    return sorted(selected)


def compute_group_weights(
    groups: Sequence[str],
    *,
    mode: str = "inv_sqrt",
    max_weight: float = 4.0,
) -> list[float]:
    """Compute normalized per-sample group weights (mean == 1.0)."""
    if not groups:
        return []
    cnt = Counter(str(g) for g in groups)
    raw: list[float] = []
    for g in groups:
        c = float(cnt[str(g)])
        if mode == "inv_sqrt":
            w = 1.0 / float(np.sqrt(c))
        elif mode == "inv":
            w = 1.0 / c
        else:
            raise ValueError(f"Unsupported weight mode: {mode}")
        raw.append(w)
    arr = np.asarray(raw, dtype=np.float64)
    arr = arr / max(float(arr.mean()), 1e-12)
    if max_weight > 0:
        arr = np.minimum(arr, float(max_weight))
        arr = arr / max(float(arr.mean()), 1e-12)
    return [round(float(v), 6) for v in arr]


def build_stratified_group_folds(
    groups: Sequence[str],
    y: Sequence[int],
    *,
    n_folds: int = 5,
    exclude_from_cap_check: Sequence[str] = ("mobdrone:official_training",),
) -> dict[str, Any]:
    """Assign every group deterministically to one fold balancing pos count then total count."""
    if len(groups) != len(y):
        raise ValueError("groups and y must have identical length")
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")

    g_tot: Counter[str] = Counter()
    g_pos: Counter[str] = Counter()
    for g, lbl in zip(groups, y):
        gs = str(g)
        g_tot[gs] += 1
        if int(lbl) == 1:
            g_pos[gs] += 1

    if len(g_tot) < n_folds:
        raise ValueError(f"Need at least {n_folds} unique groups, got {len(g_tot)}")

    fold_pos = [0] * n_folds
    fold_neg = [0] * n_folds
    fold_tot = [0] * n_folds
    fold_groups: list[list[str]] = [[] for _ in range(n_folds)]
    fold_of_group: dict[str, int] = {}

    # Pass 1: groups containing positives (balance pos count, then total count)
    pos_groups = sorted((g for g in g_tot if g_pos[g] > 0), key=lambda g: (-g_pos[g], -g_tot[g], g))
    for g in pos_groups:
        f_idx = min(range(n_folds), key=lambda k: (fold_pos[k], fold_tot[k], k))
        fold_of_group[g] = f_idx
        fold_groups[f_idx].append(g)
        fold_pos[f_idx] += g_pos[g]
        fold_neg[f_idx] += g_tot[g] - g_pos[g]
        fold_tot[f_idx] += g_tot[g]

    # Pass 2: negative-only groups (balance neg count, then total count)
    neg_groups = sorted((g for g in g_tot if g_pos[g] == 0), key=lambda g: (-g_tot[g], g))
    for g in neg_groups:
        f_idx = min(range(n_folds), key=lambda k: (fold_neg[k], fold_tot[k], k))
        fold_of_group[g] = f_idx
        fold_groups[f_idx].append(g)
        fold_neg[f_idx] += g_tot[g]
        fold_tot[f_idx] += g_tot[g]

    excl = set(exclude_from_cap_check)
    worst_share = 0.0
    per_fold: list[dict[str, Any]] = []
    for k in range(n_folds):
        held = set(fold_groups[k])
        tr_counts = {g: c for g, c in g_tot.items() if g not in held and g not in excl}
        tr_sum = sum(tr_counts.values())
        if tr_sum > 0:
            worst_share = max(worst_share, max(tr_counts.values()) / tr_sum)
        per_fold.append({
            "fold": k,
            "num_groups": len(fold_groups[k]),
            "total": fold_tot[k],
            "pos": fold_pos[k],
            "neg": fold_tot[k] - fold_pos[k],
        })

    return {
        "n_folds": n_folds,
        "fold_of_group": dict(sorted(fold_of_group.items())),
        "per_fold": per_fold,
        "max_train_group_share": round(float(worst_share), 6),
        "meets_15pct_rule": bool(worst_share <= 0.15),
    }
