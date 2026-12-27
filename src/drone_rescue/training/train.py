"""掩码 TCN 训练（Task 11）。

硬约束：
- 输入用 payload（features/mask/frame_y/lengths），变长窗口在训练侧补位，补位不参与损失；
- 双头损失：window 头 + frame 头（``masked_multi_task_loss`` 接受溺水类 logit）；
- **删全集重训**：部署权重来自 K 折模型的参数平均，而不是在全集上再训一个模型
  （原 train.py:237-239 的版本让上报的 CV 指标和最终权重吃过同一批数据）。

torch 延迟导入：脚手架允许在无 torch 环境收集测试。
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from drone_rescue.data.manifest import source_group_identity
from drone_rescue.temporal.losses import masked_multi_task_loss

REQUIRED_PAYLOAD_KEYS = ("features", "mask", "frame_y", "lengths")
NUM_CLASSES = 2


def _training_payload(payload: dict) -> dict:
    """Exclude holdouts from every training entry point, including single-fold runs."""
    splits = payload.get("splits")
    if splits is None:
        return payload
    if len(splits) != len(payload["lengths"]):
        raise ValueError("splits must contain one entry per window")
    if set(splits) - {"train", "val", "test"}:
        raise ValueError("splits must be train, val, or test")
    if payload.get("label_mode") == "endpoint_v3" and set(splits) != {"train"}:
        raise ValueError("V3 cross-validation requires train-only windows")
    if "test" not in splits:
        return payload
    if set(splits) == {"test"}:
        raise ValueError("no train or val windows in payload")

    groups = payload.get("groups")
    if groups is None:
        groups = payload.get("track_ids")
    if groups is not None:
        held_out = {source_group_identity(group) for group, split in zip(groups, splits, strict=True)
                    if split == "test"}
        if any(source_group_identity(group) in held_out and split != "test"
               for group, split in zip(groups, splits, strict=True)):
            raise ValueError("a held-out source group also appears in train or val")

    from drone_rescue.data.build import subset_payload

    return subset_payload(payload, {"train", "val"})


@dataclass(frozen=True)
class TrainConfig:
    folds: int = 5
    epochs: int = 60
    seed: int = 42
    device: str = "cpu"
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 2e-3
    hidden_dim: int = 128
    kernel_size: int = 3
    dropout: float = 0.35
    dilations: tuple[int, ...] = (1, 2, 4)
    frame_weight: float = 0.3
    label_smoothing: float = 0.05
    patience: int = 15
    short_track_min: int | None = None


def load_feature_payload(path) -> dict:
    """读 payload 并校验 REQUIRED_PAYLOAD_KEYS，缺键抛 ValueError（含缺失键名）。"""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    missing = [key for key in REQUIRED_PAYLOAD_KEYS if key not in payload]
    if missing:
        raise ValueError(f"feature payload missing required keys: {', '.join(missing)}")
    return payload


def _dense_payload(payload: dict):
    """紧凑 features（Σlengths, D）→ 补位后的 (N, window, D)，并校验所有对齐关系。"""
    import torch

    features = torch.as_tensor(payload["features"]).float()
    mask = torch.as_tensor(payload["mask"]).bool()
    frame_y = torch.as_tensor(payload["frame_y"]).long()
    lengths = torch.as_tensor(payload["lengths"]).long()

    if features.ndim != 2:
        raise ValueError(f"features must be 2-D, got shape {tuple(features.shape)}")
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {tuple(mask.shape)}")
    n_windows, window = mask.shape
    if lengths.numel() != n_windows:
        raise ValueError(
            f"lengths has {lengths.numel()} entries, expected {n_windows} (one per window)"
        )
    if int(lengths.min()) < 1 or int(lengths.max()) > window:
        raise ValueError(
            f"lengths must be in 1..{window}, got {lengths.tolist()}"
        )
    if int(lengths.sum()) != features.shape[0]:
        raise ValueError(
            f"lengths sum {int(lengths.sum())} != features rows {features.shape[0]}"
        )
    if frame_y.numel() != features.shape[0]:
        raise ValueError(
            f"frame_y has {frame_y.numel()} entries, expected {features.shape[0]}"
        )

    expected_mask = torch.zeros((n_windows, window), dtype=torch.bool)
    for index, length in enumerate(lengths.tolist()):
        expected_mask[index, :length] = True
    endpoint = payload.get("label_mode") == "endpoint_v3"
    if endpoint:
        if not torch.equal(torch.as_tensor(payload["frame_y"]), frame_y):
            raise ValueError("non-integral per-frame annotation")
        if not torch.equal(torch.as_tensor(payload["mask"]), mask):
            raise ValueError("non-binary observation mask")
        if not payload.get("groups") or any(not isinstance(g, str) or not g.strip() for g in payload["groups"]):
            raise ValueError("V3 requires explicit source groups")
        if (mask & ~expected_mask).any() or (mask.sum(1)<3).any():
            raise ValueError("invalid temporal support")
    elif not torch.equal(mask, expected_mask):
        raise ValueError("mask rows must be True prefixes of lengths (no holes)")

    dense = features.new_zeros((n_windows, window, features.shape[1]))
    dense_frame_y = torch.zeros((n_windows, window), dtype=torch.long)
    offset = 0
    for index, length in enumerate(lengths.tolist()):
        dense[index, :length] = features[offset:offset + length]
        dense_frame_y[index, :length] = frame_y[offset:offset + length]
        offset += length

    if endpoint:
        if not ((dense_frame_y==0)|(dense_frame_y==1)|(dense_frame_y==-100)).all():
            raise ValueError("invalid per-frame annotation")
        dense_frame_y[~mask]=-100
        dense[~mask]=0
        if not torch.isfinite(dense).all():
            raise ValueError("nonfinite observed motion")
        last=(mask.long()*torch.arange(window)).amax(1)
        derived_labels=dense_frame_y[torch.arange(n_windows),last]
        if (derived_labels<0).any():
            raise ValueError("unknown endpoint")
    else:
        derived_labels = dense_frame_y.sum(dim=1).clamp(max=1)
    labels = payload.get("labels")
    if labels is None:
        labels = derived_labels
    else:
        if endpoint and not torch.equal(torch.as_tensor(labels), derived_labels):
            raise ValueError("labels must equal last valid frame")
        labels = torch.as_tensor(labels).long()
        if labels.numel() != n_windows:
            raise ValueError(
                f"labels has {labels.numel()} entries, expected {n_windows}"
            )
        if not torch.equal(labels, derived_labels):
            raise ValueError("labels must equal last valid frame" if endpoint else
                             "labels must equal any-frame(frame_y) within each window")

    groups = payload.get("groups")
    if groups is None:
        groups = payload.get("track_ids")
    if groups is None:
        groups = [str(index) for index in range(n_windows)]
    groups = list(groups)
    if len(groups) != n_windows:
        raise ValueError(f"groups has {len(groups)} entries, expected {n_windows}")

    feature_dim = payload.get("feature_dim")
    if feature_dim is not None and int(feature_dim) != features.shape[1]:
        raise ValueError(
            f"feature_dim {int(feature_dim)} != features width {features.shape[1]}"
        )
    return dense, mask, dense_frame_y, labels, lengths, groups


def _assign_folds(groups: list[str], labels: list[int], folds: int, seed: int) -> dict:
    """按源组做分层折分配：同一 group 的窗口必须落在同一折。"""
    if folds < 2:
        raise ValueError(f"folds must be >= 2, got {folds}")
    identities = {group: source_group_identity(group) for group in groups}
    if len(set(identities.values())) < folds:
        raise ValueError("not enough groups for grouped folds")

    labels_by_group: dict[str, Counter] = defaultdict(Counter)
    for group, label in zip(groups, labels, strict=True):
        labels_by_group[identities[group]][int(label)] += 1
    group_list = sorted(labels_by_group)
    total = Counter(int(label) for label in labels)
    rng = random.Random(seed)
    best_score = math.inf
    best = None
    for _ in range(5000):
        assignment = {group: rng.randrange(folds) for group in group_list}
        counts = {fold: Counter() for fold in range(folds)}
        for group, fold in assignment.items():
            counts[fold].update(labels_by_group[group])
        score = 0.0
        for fold in range(folds):
            for label in (0, 1):
                target = total[label] / folds
                score += ((counts[fold][label] - target) / max(target, 1.0)) ** 2
                if counts[fold][label] == 0:
                    score += 10.0
        if score < best_score:
            best_score = score
            best = assignment
    return {group: best[identity] for group, identity in identities.items()}


def _selection_score(y_true, probabilities) -> float:
    """早停判据：balanced_accuracy + F1（窗口头 OOF 概率）。"""
    predicted = probabilities >= 0.5
    positive = y_true == 1
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    tn = int((~predicted & ~positive).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return (recall + specificity) / 2 + f1


def _resolve_device(name: str):
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(name, str) and name.isdigit():
        return torch.device(
            f"cuda:{name}" if torch.cuda.is_available() else "cpu"
        )
    return torch.device(name)


def _build_model(cfg: TrainConfig, feature_dim: int, device):
    from drone_rescue.temporal.tcn import TCNClassifier

    return TCNClassifier(
        feature_dim=feature_dim,
        hidden_dim=cfg.hidden_dim,
        layers=len(cfg.dilations),
        kernel_size=cfg.kernel_size,
        dropout=cfg.dropout,
        num_classes=NUM_CLASSES,
        dilations=cfg.dilations,
    ).to(device)


def _endpoint_prefix(mask, targets, minimum):
    """Sample a labelled endpoint without compressing missing clock slots."""
    import torch

    positions = torch.arange(mask.shape[1], device=mask.device)
    eligible = mask & (targets != -100) & (mask.cumsum(1) >= max(3, minimum))
    last = (positions * mask).amax(1)
    scores = torch.rand(mask.shape, device=mask.device).masked_fill(~eligible, -1.)
    shorten = eligible.any(1) & (torch.rand(len(mask), device=mask.device) < .5)
    end = torch.where(shorten, scores.argmax(1), last)
    return mask & (positions <= end[:, None]), targets.gather(1, end[:, None]).squeeze(1)


def _train_fold(
    dense,
    mask,
    frame_y,
    labels,
    train_indices,
    val_indices,
    cfg: TrainConfig,
    feature_dim: int,
    seed: int,
    endpoint: bool = False,
) -> dict:
    import torch
    import torch.nn as nn

    random.seed(seed)
    device = _resolve_device(cfg.device)
    # Keep learned channels aligned across folds before averaging their weights.
    torch.manual_seed(cfg.seed)
    model = _build_model(cfg, feature_dim, device)
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.epochs, 1)
    )
    best_state = None
    best_score = -math.inf
    stale = 0
    for _epoch in range(1, cfg.epochs + 1):
        model.train()
        permutation = train_indices[torch.randperm(len(train_indices))]
        for start in range(0, len(permutation), cfg.batch_size):
            batch = permutation[start:start + cfg.batch_size]
            if len(batch) < 1:
                continue
            batch_x = dense[batch].to(device)
            batch_mask = mask[batch].to(device)
            frame_targets = frame_y[batch].to(device)
            window_targets = labels[batch].to(device)
            if endpoint and cfg.short_track_min is not None:
                batch_mask, window_targets = _endpoint_prefix(batch_mask, frame_targets, cfg.short_track_min)
            elif cfg.short_track_min is not None:
                lengths = batch_mask.sum(dim=1)
                minimum = lengths.clamp(max=cfg.short_track_min)
                sampled = minimum + (
                    torch.rand(len(batch), device=device) * (lengths - minimum + 1)
                ).long()
                lengths = torch.where(torch.rand(len(batch), device=device) < 0.5, sampled, lengths)
                batch_mask = torch.arange(batch_mask.shape[1], device=device) < lengths[:, None]
                window_targets = (frame_targets.bool() & batch_mask).any(dim=1).long()
            window_logits, frame_logits = model(batch_x, batch_mask)
            # 二分类 softmax 的 logit(p1) = z1 - z0；损失函数接受单 logit。
            loss = masked_multi_task_loss(
                window_logits[:, 1] - window_logits[:, 0],
                frame_logits[..., 1] - frame_logits[..., 0],
                batch_mask & (frame_targets != -100),
                window_targets,
                frame_targets,
                frame_weight=cfg.frame_weight,
                label_smoothing=cfg.label_smoothing,
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        scheduler.step()
        if len(val_indices):
            model.eval()
            with torch.inference_mode():
                window_logits, _ = model(
                    dense[val_indices].to(device), mask[val_indices].to(device)
                )
                probabilities = torch.softmax(window_logits, dim=1)[:, 1].cpu()
            score = _selection_score(labels[val_indices], probabilities)
        else:
            score = 0.0
        if score > best_score:
            best_score = score
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }


def train_fold(payload: dict, fold_idx: int, cfg: TrainConfig) -> dict:
    """训练单折，返回该折 state_dict（部署权重不做全集重训）。"""
    import torch

    dense, mask, frame_y, labels, _lengths, groups = _dense_payload(_training_payload(payload))
    if cfg.short_track_min is not None and not 2 <= cfg.short_track_min <= mask.shape[1]:
        raise ValueError("short_track_min must be at least two and fit the training window")
    if len(set(labels.tolist())) < 2:
        raise ValueError("TCN training requires both classes")
    fold_map = _assign_folds(groups, labels.tolist(), cfg.folds, cfg.seed)
    fold_ids = torch.tensor([fold_map[group] for group in groups])
    if not 0 <= fold_idx < cfg.folds:
        raise ValueError(f"fold_idx {fold_idx} outside 0..{cfg.folds - 1}")
    val_indices = torch.nonzero(fold_ids == fold_idx, as_tuple=False).flatten()
    train_indices = torch.nonzero(fold_ids != fold_idx, as_tuple=False).flatten()
    if len(torch.unique(labels[train_indices])) < 2:
        raise ValueError(f"fold {fold_idx} training side has a single class")
    return _train_fold(
        dense, mask, frame_y, labels, train_indices, val_indices,
        cfg, int(dense.shape[2]), cfg.seed + fold_idx,
        endpoint=payload.get("label_mode") == "endpoint_v3",
    )


def average_fold_params(fold_states: list[dict]) -> dict:
    """折参数平均 → 部署权重（替代全集重训）。"""
    import torch

    if not fold_states:
        raise ValueError("average_fold_params needs at least one fold state_dict")
    keys = set(fold_states[0])
    for state in fold_states[1:]:
        if set(state) != keys:
            raise ValueError("fold state_dicts have different key sets")
    averaged: dict = {}
    for key in sorted(keys):
        tensors = [state[key] for state in fold_states]
        first = tensors[0]
        if any(tuple(t.shape) != tuple(first.shape) for t in tensors):
            raise ValueError(f"fold parameter {key!r} has inconsistent shapes")
        if first.is_floating_point():
            averaged[key] = torch.stack(
                [tensor.to(torch.float32) for tensor in tensors]
            ).mean(dim=0).to(first.dtype)
        else:
            if any(not torch.equal(tensor, first) for tensor in tensors[1:]):
                raise ValueError(
                    f"non-float buffer {key!r} differs across folds; parameter "
                    "averaging would silently drop it"
                )
            averaged[key] = first.clone()
    return averaged


def predict_probabilities(payload: dict, state: dict, cfg: TrainConfig, indices=None):
    """用一份 state_dict 对 payload（或指定行）打分，返回溺水类概率（numpy）。"""
    import torch

    dense, mask, _frame_y, _labels, _lengths, _groups = _dense_payload(payload)
    if indices is not None:
        dense = dense[indices]
        mask = mask[indices]
    device = _resolve_device(cfg.device)
    model = _build_model(cfg, int(dense.shape[2]), device)
    model.load_state_dict(state)
    model.eval()
    with torch.inference_mode():
        window_logits, _ = model(dense.to(device), mask.to(device))
        probabilities = torch.softmax(window_logits, dim=1)[:, 1].cpu().numpy()
    return probabilities


def train_cv(payload: dict, cfg: TrainConfig) -> tuple[dict, dict]:
    """K 折训练并返回折参数平均后的部署权重与报告（绝无全集重训）。"""
    import torch

    payload = _training_payload(payload)
    dense, _mask, _frame_y, labels, _lengths, groups = _dense_payload(payload)
    fold_map = _assign_folds(groups, labels.tolist(), cfg.folds, cfg.seed)
    fold_ids = [
        fold_map[group] for group in groups
    ]
    fold_states: list[dict] = []
    fold_train_sizes: list[int] = []
    fold_indices: list[int] = []
    oof = torch.full((int(dense.shape[0]),), float("nan"))
    total = int(dense.shape[0])
    for fold_idx in range(cfg.folds):
        train_size = sum(1 for fold in fold_ids if fold != fold_idx)
        if train_size >= total:
            raise RuntimeError("fold training side covers every window: full-set retrain")
        try:
            state = train_fold(payload, fold_idx, cfg)
        except ValueError as exc:
            if "single class" not in str(exc):
                raise
            continue
        fold_states.append(state)
        fold_train_sizes.append(train_size)
        fold_indices.append(fold_idx)
        fold_ids_tensor = torch.tensor(fold_ids)
        val_indices = torch.nonzero(
            fold_ids_tensor == fold_idx, as_tuple=False
        ).flatten()
        probabilities = predict_probabilities(payload, state, cfg, val_indices)
        oof[val_indices] = torch.as_tensor(probabilities)
    if not fold_states:
        raise RuntimeError("no fold model was trained")
    deployment = average_fold_params(fold_states)
    report = {
        "folds": cfg.folds,
        "folds_trained": len(fold_states),
        "fold_indices": fold_indices,
        "fold_train_sizes": fold_train_sizes,
        "fold_membership": {group: fold for group, fold in fold_map.items()},
        "aggregation": "fold_param_average",
        "independent_holdout": False,
        "oof_probabilities": oof.tolist(),
        "oof_labels": labels.tolist(),
        "oof_groups": list(groups),
        "note": "部署权重是各折模型的参数平均；指标为 grouped OOF 估计，"
                "相对真正的独立测试集偏乐观。",
    }
    return deployment, report


def train_tcn(
    feature_path,
    weights_path,
    metrics_path,
    *,
    epochs: int = 60,
    folds: int = 5,
    seed: int = 42,
    device: str = "cpu",
    dilations: tuple[int, ...] = (1, 2, 4),
    frame_weight: float = 0.3,
    label_smoothing: float = 0.05,
    max_per_minute: float = 1.0,
    short_track_min: int | None = None,
) -> dict:
    """K 折训练 → 折参数平均 checkpoint 和窗口级诊断。"""
    import json

    import numpy as np
    import torch

    from drone_rescue.calibration import (
        DEFAULT_BOUNDS,
        fit_temperature,
    )
    from drone_rescue.evaluation.metrics import binary_metrics

    if not math.isfinite(max_per_minute) or max_per_minute <= 0:
        raise ValueError("max_per_minute must be positive and finite")
    payload = load_feature_payload(feature_path)
    cfg = TrainConfig(
        folds=folds, epochs=epochs, seed=seed, device=device,
        dilations=dilations, frame_weight=frame_weight,
        label_smoothing=label_smoothing,
        short_track_min=short_track_min,
    )
    state, fold_report = train_cv(payload, cfg)
    probabilities = np.asarray(fold_report["oof_probabilities"], dtype=float)
    labels = np.asarray(fold_report["oof_labels"], dtype=int)
    valid = np.isfinite(probabilities)
    if set(labels[valid].tolist()) != {0, 1}:
        raise RuntimeError("finite out-of-fold predictions must cover both classes")
    metrics = binary_metrics(labels[valid], probabilities[valid])
    clipped = np.clip(probabilities[valid], 1e-7, 1 - 1e-7)
    logits = np.log(clipped / (1 - clipped))
    notes = [
        "OOF 来自各折单模型；独立验证需使用折参数平均后的权重。",
        "告警阈值需用连续视频回放，按实际时长和事件预算校准。",
    ]
    try:
        temperature = float(fit_temperature(logits, labels[valid]))
    except ValueError as exc:
        temperature = 1.0
        notes.append(f"温度拟合失败，回落到 1.0: {exc}")
    temperature_at_bound = temperature >= DEFAULT_BOUNDS[1] - 1e-2
    if temperature_at_bound:
        notes.append(
            f"温度 {temperature:.4f} 顶到搜索上界 {DEFAULT_BOUNDS[1]}：温度缩放无偏置项，"
            "无法搬移先验，该温度不应视为已收敛的校准。"
        )
    oof_candidate = (
        metrics["balanced_accuracy"] >= 0.6
        and metrics["auc"] >= 0.6
        and metrics["recall"] >= 0.5
    )
    checkpoint = {
        "state_dict": state,
        "feature_dim": int(payload["features"].shape[1]),
        "window": int(payload["mask"].shape[1]),
        "hidden_dim": cfg.hidden_dim,
        "layers": len(cfg.dilations),
        "kernel_size": cfg.kernel_size,
        "dropout": cfg.dropout,
        "num_classes": NUM_CLASSES,
        "dilations": tuple(cfg.dilations),
        "min_length": min(4, int(payload["mask"].shape[1])) if short_track_min is None else short_track_min,
        "threshold": 0.5,
        "calibrated_threshold": None,
        "false_alerts_per_minute_budget": float(max_per_minute),
        "temperature": temperature,
        "temperature_at_search_bound": bool(temperature_at_bound),
        "use_tcn": False,
        "cv_metrics": metrics,
        "training_groups": sorted(set(fold_report["oof_groups"])),
        "folds": fold_report["folds_trained"],
        "fold_train_sizes": fold_report["fold_train_sizes"],
    }
    if "feature_profile" in payload:
        checkpoint["feature_profile"] = payload["feature_profile"]
    weights_path = Path(weights_path)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, weights_path)
    metrics_payload = {
        "samples": int(len(labels)),
        "groups": len(set(fold_report["oof_groups"])),
        "folds": fold_report["folds"],
        "folds_trained": fold_report["folds_trained"],
        "fold_train_sizes": fold_report["fold_train_sizes"],
        "pooled_oof": metrics,
        "temperature": temperature,
        "temperature_at_search_bound": bool(temperature_at_bound),
        "calibrated_threshold": None,
        "false_alerts_per_minute_budget": float(max_per_minute),
        "oof_candidate": bool(oof_candidate),
        "use_tcn": False,
        "dilations": list(cfg.dilations),
        "frame_weight": float(cfg.frame_weight),
        "short_track_min": short_track_min,
        "label_smoothing": float(cfg.label_smoothing),
        "oof": {
            "probabilities": [float(prob) if finite else None
                              for prob, finite in zip(probabilities, valid, strict=True)],
            "labels": labels.tolist(),
            "groups": fold_report["oof_groups"],
        },
        "protocol": {
            "aggregation": "fold_param_average",
            "independent_holdout": False,
            "note": "温度为 OOF 诊断产物；告警阈值需要视频事件校准。",
        },
        "notes": notes,
    }
    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
    )
    return metrics_payload
