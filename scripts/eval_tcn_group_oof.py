"""Leak-free stratified group-heldout OOF evaluation for temporal behavior TCNs."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from drone_rescue.calibration import fit_temperature
from drone_rescue.temporal.motion import MOTION_PROFILE, MULTIMODAL_DIM, MULTIMODAL_PROFILE
from drone_rescue.temporal.tcn import TCNClassifier, WaterMotionKinTCN, WaterMotionStdKinTCN, WaterMotionTCN
from drone_rescue.training.paired import source_pairs
from drone_rescue.training.train import _dense_payload, load_feature_payload
from scripts.train_paired_motion import (
    _train_motion_net,
    apply_logit_bias,
    calibrate_group_temperature_and_bias,
)


def compute_binary_metrics(probs: list[float], labels: list[int], threshold: float = 0.5) -> dict:
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probs, dtype=float)
    pos = y == 1
    neg = y == 0
    if not pos.any() or not neg.any():
        raise ValueError("both positive and negative labels are required")
    pred = p >= threshold
    tp = int((pred & pos).sum())
    tn = int((~pred & neg).sum())
    fp = int((pred & neg).sum())
    fn = int((~pred & pos).sum())
    tpr = tp / max(int(pos.sum()), 1)
    tnr = tn / max(int(neg.sum()), 1)
    bacc = 0.5 * (tpr + tnr)
    f1_pos = 2 * tp / max(2 * tp + fp + fn, 1)
    f1_neg = 2 * tn / max(2 * tn + fp + fn, 1)

    # Exact ROC-AUC via Mann-Whitney rank statistic (handles ties)
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty_like(p, dtype=float)
    i = 0
    n = len(p)
    while i < n:
        j = i + 1
        while j < n and p[order[j]] == p[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    roc_auc = float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    best_bacc, best_thr = bacc, threshold
    for thr in sorted({round(float(v), 4) for v in np.linspace(0.1, 0.9, 81)} | {0.5}):
        pr = p >= thr
        t_pos = float((pr & pos).sum()) / max(n_pos, 1)
        t_neg = float((~pr & neg).sum()) / max(n_neg, 1)
        cand = 0.5 * (t_pos + t_neg)
        if cand > best_bacc:
            best_bacc, best_thr = cand, float(thr)

    return dict(
        threshold=float(threshold),
        balanced_accuracy=float(bacc),
        best_balanced_accuracy=float(best_bacc),
        best_threshold=float(best_thr),
        roc_auc=float(roc_auc),
        macro_f1=float(0.5 * (f1_pos + f1_neg)),
        pos_recall=float(tpr),
        neg_specificity=float(tnr),
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        total=int(n),
    )


def assign_group_folds(groups: list[str], labels: list[int], n_folds: int) -> tuple[dict[str, int], int]:
    """Assign each source group to a fold preserving positive/negative group stratification."""
    by_group_labels: dict[str, set[int]] = defaultdict(set)
    by_group_count: dict[str, int] = defaultdict(int)
    for g, y in zip(groups, labels, strict=True):
        by_group_labels[g].add(int(y))
        by_group_count[g] += 1

    pos_groups = sorted([g for g, ys in by_group_labels.items() if 1 in ys], key=lambda g: (-by_group_count[g], g))
    neg_only_groups = sorted([g for g, ys in by_group_labels.items() if 1 not in ys], key=lambda g: (-by_group_count[g], g))
    k = min(n_folds, len(pos_groups), len([g for g, ys in by_group_labels.items() if 0 in ys]))
    if k < 2:
        raise ValueError(f"need at least 2 positive and 2 negative groups, got {len(pos_groups)} pos")

    fold_of: dict[str, int] = {}
    fold_sizes = [0] * k
    for i, g in enumerate(pos_groups):
        # Greedy least-loaded stratified round within each k-block
        if i % k == 0:
            order = sorted(range(k), key=lambda f: fold_sizes[f])
        f_idx = order[i % k]
        fold_of[g] = f_idx
        fold_sizes[f_idx] += by_group_count[g]
    for i, g in enumerate(neg_only_groups):
        f_idx = min(range(k), key=lambda f: fold_sizes[f])
        fold_of[g] = f_idx
        fold_sizes[f_idx] += by_group_count[g]
    return fold_of, k


def evaluate_group_oof(
    features_path: Path,
    initial_path: Path | None,
    *,
    branch: str = "all",
    relative: bool = True,
    relative_kin: bool = False,
    relative_kin_std: bool = False,
    folds: int = 5,
    epochs: int = 12,
    lr: float = 0.0003,
    label_smoothing: float = 0.05,
    seeds: tuple[int, ...] = (42,),
    device: str = "cuda:0",
    weight_decay: float = 0.02,
    dropout: float = 0.35,
    pos_weight: float = 1.0,
    steps_per_epoch: int = 0,
    cos_lr: bool = False,
    modality_dropout: float = 0.0,
    zero_app: bool = False,
    feature_noise: float = 0.0,
    time_mask: float = 0.0,
    group_balanced: bool = False,
    calibrate_bias: bool = False,
    hidden_dim: int = 128,
    layers: int = 3,
    no_perturb: bool = False,
) -> dict:
    data = load_feature_payload(features_path)
    enc = None if initial_path is None else torch.load(initial_path, map_location="cpu", weights_only=True)
    profile = data["feature_profile"]
    if profile not in (MOTION_PROFILE, MULTIMODAL_PROFILE):
        raise ValueError(f"unsupported profile: {profile}")
    x, mask, frames, y, lengths, groups = _dense_payload(data)
    views = data.get("views") or ["surface"] * len(groups)
    if branch != "all":
        keep = [i for i, v in enumerate(views) if v == branch]
        if not keep:
            raise ValueError(f"no windows for branch={branch}")
        x, mask, frames, y, lengths = [v[keep] for v in (x, mask, frames, y, lengths)]
        groups = [groups[i] for i in keep]
        views = [views[i] for i in keep]

    y_list = y.tolist()
    fold_of, k = assign_group_folds(groups, y_list, folds)
    model_type = (
        WaterMotionStdKinTCN if relative_kin_std
        else (WaterMotionKinTCN if relative_kin else (WaterMotionTCN if relative else TCNClassifier))
    )
    oof_logits = [0.0] * len(groups)
    oof_probs = [0.0] * len(groups)
    covered = [False] * len(groups)
    fold_reports = []

    for fold in range(k):
        tr = [i for i, g in enumerate(groups) if fold_of[g] != fold]
        va = [i for i, g in enumerate(groups) if fold_of[g] == fold]
        tr_groups = [groups[i] for i in tr]
        va_groups = {groups[i] for i in va}
        assert not (set(tr_groups) & va_groups), "group leakage detected!"
        if not no_perturb and not source_pairs(tr_groups, y[tr].tolist()):
            raise ValueError(f"fold {fold} has no within-source positive/negative pairs in train")

        fold_bias = 0.0
        if calibrate_bias:
            _, fold_bias, _ = calibrate_group_temperature_and_bias(
                x[tr], mask[tr], frames[tr], y[tr], lengths[tr], tr_groups, enc,
                model_type=model_type, epochs=epochs, lr=lr,
                label_smoothing=label_smoothing, seed=seeds[0], device=device,
                weight_decay=weight_decay, dropout=dropout, pos_weight=pos_weight,
                steps_per_epoch=steps_per_epoch, cos_lr=cos_lr,
                modality_dropout=modality_dropout, zero_app=zero_app,
                feature_noise=feature_noise, time_mask=time_mask,
                group_balanced=group_balanced, hidden_dim=hidden_dim,
                layers=layers, no_perturb=no_perturb,endpoint=data.get('label_mode')=='endpoint_v3',
            )

        seed_logits = []
        seed_probs = []
        for seed in seeds:
            net, _, _ = _train_motion_net(
                x[tr], mask[tr], frames[tr], y[tr], lengths[tr], tr_groups, enc,
                model_type=model_type, epochs=epochs, lr=lr,
                label_smoothing=label_smoothing, seed=seed, device=device,
                weight_decay=weight_decay, dropout=dropout, pos_weight=pos_weight,
                steps_per_epoch=steps_per_epoch, cos_lr=cos_lr,
                modality_dropout=modality_dropout, zero_app=zero_app,
                feature_noise=feature_noise, time_mask=time_mask,
                group_balanced=group_balanced, hidden_dim=hidden_dim,
                layers=layers, no_perturb=no_perturb,endpoint=data.get('label_mode')=='endpoint_v3',
            )
            apply_logit_bias(net, fold_bias)
            net.eval()
            with torch.inference_mode():
                vx = x[va].to(device)
                if zero_app and vx.shape[-1] == MULTIMODAL_DIM:
                    vx = vx.clone()
                    vx[..., 44:] = 0.
                logits, _ = net(vx, mask[va].to(device))
                probs = logits.softmax(1)[:, 1].cpu().numpy()
                diffs = (logits[:, 1] - logits[:, 0]).cpu().numpy()
                seed_logits.append(diffs)
                seed_probs.append(probs)

        avg_logits = np.mean(seed_logits, axis=0)
        avg_probs = np.mean(seed_probs, axis=0)
        for pos_idx, orig_idx in enumerate(va):
            oof_logits[orig_idx] = float(avg_logits[pos_idx])
            oof_probs[orig_idx] = float(avg_probs[pos_idx])
            covered[orig_idx] = True
        fold_reports.append(dict(
            fold=fold,
            val_windows=len(va),
            val_pos=int(y[va].sum().item()),
            val_groups=sorted(va_groups),
        ))

    assert all(covered), "not all windows covered by OOF"
    overall = compute_binary_metrics(oof_probs, y_list)
    fitted_t = min(4.0, max(1.0, float(fit_temperature(oof_logits, y_list))))
    cal_probs = [1.0 / (1.0 + math.exp(-lg / fitted_t)) for lg in oof_logits]
    calibrated = compute_binary_metrics(cal_probs, y_list)

    per_view = {}
    for vw in sorted(set(views)):
        idxs = [i for i, v in enumerate(views) if v == vw]
        vy = [y_list[i] for i in idxs]
        if len(set(vy)) == 2:
            per_view[vw] = compute_binary_metrics([oof_probs[i] for i in idxs], vy)

    per_group: dict[str, dict] = {}
    for g in sorted(set(groups)):
        idxs = [i for i, gg in enumerate(groups) if gg == g]
        gy = [y_list[i] for i in idxs]
        gp = [oof_probs[i] for i in idxs]
        acc = sum(int((p >= 0.5) == bool(yy)) for p, yy in zip(gp, gy)) / len(idxs)
        per_group[g] = dict(
            windows=len(idxs),
            pos_windows=sum(gy),
            neg_windows=len(gy) - sum(gy),
            acc_at_0_5=round(acc, 4),
            mean_prob=round(float(np.mean(gp)), 4),
        )

    return dict(
        features=str(features_path),
        profile=profile,
        feature_dim=int(x.shape[-1]),
        branch=branch,
        relative=relative,
        folds=k,
        epochs=epochs,
        lr=lr,
        label_smoothing=label_smoothing,
        seeds=list(seeds),
        overall=overall,
        fitted_temperature=fitted_t,
        heldout_logits=oof_logits,
        heldout_labels=y_list,
        heldout_groups=groups,
        calibrated=calibrated,
        per_view=per_view,
        per_group=per_group,
        fold_details=fold_reports,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--initial", type=Path, default=None)
    p.add_argument("--no-initial", action="store_true")
    p.add_argument("--branch", choices=("all", "surface", "aerial"), default="all")
    p.add_argument("--relative", action="store_true")
    p.add_argument("--relative-kin", action="store_true")
    p.add_argument("--relative-kin-std", action="store_true")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--no-perturb", action="store_true")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--seeds", default="42")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--dropout", type=float, default=0.35)
    p.add_argument("--pos-weight", type=float, default=1.0)
    p.add_argument("--steps-per-epoch", type=int, default=0)
    p.add_argument("--cos-lr", action="store_true")
    p.add_argument("--modality-dropout", type=float, default=0.0)
    p.add_argument("--zero-app", action="store_true")
    p.add_argument("--feature-noise", type=float, default=0.0)
    p.add_argument("--time-mask", type=float, default=0.0)
    p.add_argument("--group-balanced", action="store_true")
    p.add_argument("--calibrate-bias", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.initial is None and not args.no_initial:
        p.error("provide --initial or --no-initial")
    init_path = None if args.no_initial else args.initial
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    report = evaluate_group_oof(
        args.features, init_path, branch=args.branch, relative=args.relative,
        relative_kin=args.relative_kin, relative_kin_std=args.relative_kin_std, folds=args.folds, epochs=args.epochs, lr=args.lr,
        label_smoothing=args.label_smoothing, seeds=seeds, device=args.device,
        weight_decay=args.weight_decay, dropout=args.dropout, pos_weight=args.pos_weight,
        steps_per_epoch=args.steps_per_epoch, cos_lr=args.cos_lr,
        modality_dropout=args.modality_dropout, zero_app=args.zero_app,
        feature_noise=args.feature_noise, time_mask=args.time_mask,
        group_balanced=args.group_balanced, calibrate_bias=args.calibrate_bias,
        hidden_dim=args.hidden_dim, layers=args.layers, no_perturb=args.no_perturb,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"branch={args.branch} dim={report['feature_dim']} bAcc={report['overall']['balanced_accuracy']:.4f} "
          f"(best={report['overall']['best_balanced_accuracy']:.4f}@{report['overall']['best_threshold']:.2f}) "
          f"AUC={report['overall']['roc_auc']:.4f} T={report['fitted_temperature']:.3f}")


if __name__ == "__main__":
    main()
