"""Build deterministic group-balanced training subset and 5-fold stratified group splits for R1-R6.

Writes outputs/experiments/dual_v3/supervised_v4/r1_r6_balanced_splits.json.
Does NOT modify raw .pt datasets, configs, or default weights.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from drone_rescue.training.group_balance import (
    build_stratified_group_folds,
    compute_group_weights,
    select_balanced_indices,
)

SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
CAP_PER_GROUP = 40


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="r1_r6_balanced_splits.json", help="Output filename under supervised_v4/")
    parser.add_argument("--schema", default="r1_r6_balanced_splits_v1", help="schema_version string")
    parser.add_argument("--cap", type=int, default=CAP_PER_GROUP, help="Max windows per canonical group")
    args = parser.parse_args()

    tcn = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    groups = [str(g) for g in tcn["groups"]]
    roles = [str(r) for r in tcn["roles"]]
    views = [str(v) for v in tcn["views"]]
    y = [int(v) for v in tcn["y"].tolist()]
    wids = [str(w) for w in tcn["window_ids"]]

    sel_idx = select_balanced_indices(groups, roles, order_keys=wids, cap_per_group=args.cap)

    b_groups = [groups[i] for i in sel_idx]
    b_roles = [roles[i] for i in sel_idx]
    b_views = [views[i] for i in sel_idx]
    b_y = [y[i] for i in sel_idx]

    folds_full = build_stratified_group_folds(groups, y, n_folds=5)
    folds_capped = build_stratified_group_folds(b_groups, b_y, n_folds=5)
    if not folds_capped["meets_15pct_rule"]:
        raise RuntimeError(
            f"Capped split still exceeds 15% rule: {folds_capped['max_train_group_share']:.4f}"
        )

    w_full = compute_group_weights(groups, mode="inv_sqrt", max_weight=4.0)
    w_bal = compute_group_weights(b_groups, mode="inv_sqrt", max_weight=4.0)

    before_cnt = Counter(groups)
    after_cnt = Counter(b_groups)
    capped_groups = {
        g: {"before": before_cnt[g], "after": after_cnt[g]}
        for g in sorted(before_cnt)
        if before_cnt[g] > args.cap
    }

    payload = {
        "schema_version": args.schema,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cap_per_group": args.cap,
        "all_count": len(groups),
        "balanced_count": len(sel_idx),
        "balanced_pos": sum(1 for v in b_y if v == 1),
        "balanced_neg": sum(1 for v in b_y if v == 0),
        "balanced_by_view": dict(sorted(Counter(b_views).items())),
        "balanced_by_role": dict(sorted(Counter(b_roles).items())),
        "selected_indices": sel_idx,
        "fold_of_group": folds_capped["fold_of_group"],
        "five_fold_balance_full": {
            "per_fold": folds_full["per_fold"],
            "max_train_group_share": folds_full["max_train_group_share"],
            "meets_15pct_rule": folds_full["meets_15pct_rule"],
        },
        "five_fold_balance_capped": {
            "per_fold": folds_capped["per_fold"],
            "max_train_group_share": folds_capped["max_train_group_share"],
            "meets_15pct_rule": folds_capped["meets_15pct_rule"],
        },
        "per_group_before_after": capped_groups,
        "sample_weights_full": w_full,
        "sample_weights_balanced": w_bal,
    }

    out_p = SUP / args.out
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "out": str(out_p),
        "all_count": payload["all_count"],
        "balanced_count": payload["balanced_count"],
        "balanced_pos": payload["balanced_pos"],
        "balanced_neg": payload["balanced_neg"],
        "balanced_by_view": payload["balanced_by_view"],
        "balanced_by_role": payload["balanced_by_role"],
        "uncapped_max_share": folds_full["max_train_group_share"],
        "capped_max_share": folds_capped["max_train_group_share"],
        "meets_15pct_rule": folds_capped["meets_15pct_rule"],
        "capped_groups": capped_groups,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
