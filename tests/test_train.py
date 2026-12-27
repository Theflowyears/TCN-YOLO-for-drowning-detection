"""Task 11：掩码 TCN 训练（折参数平均，无全集重训）。

锁定要点：
- ``load_feature_payload`` 校验 required 键（features/mask/frame_y/lengths），缺键 ValueError；
- **无全集重训**：部署权重来自 ``average_fold_params``（原 train.py:237-239 全集重训已废）；
- 折参数平均结果与各折 state_dict 逐参数均值一致；
- 训练输入带 mask、双头 logits（window + frame）进入掩码多任务损失；
- 变长 payload（紧凑 features + lengths）在训练侧补位，补位不参与损失。
"""
from __future__ import annotations

import json

import pytest
import torch

from drone_rescue.training.train import (
    TrainConfig,
    average_fold_params,
    load_feature_payload,
    train_cv,
    train_fold,
    train_tcn,
)

N_WINDOWS = 12
WINDOW = 6
FEATURE_DIM = 6
LENGTHS = [4, 5, 3, 6, 4, 5, 3, 4, 5, 3, 4, 6]


def _synthetic_payload() -> dict:
    torch.manual_seed(0)
    rows = []
    frame_y = []
    mask = []
    labels = []
    for index, length in enumerate(LENGTHS):
        rows.append(torch.randn(length, FEATURE_DIM))
        label = index % 2
        labels.append(label)
        frame_labels = torch.zeros(length, dtype=torch.long)
        if label:
            frame_labels[0] = 1
        frame_y.append(frame_labels)
        row_mask = torch.zeros(WINDOW, dtype=torch.bool)
        row_mask[:length] = True
        mask.append(row_mask)
    return {
        "features": torch.cat(rows),
        "mask": torch.stack(mask),
        "frame_y": torch.cat(frame_y),
        "lengths": torch.tensor(LENGTHS, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "track_ids": [f"g{index // 2}" for index in range(N_WINDOWS)],
        "feature_dim": FEATURE_DIM,
    }


def _save(tmp_path, payload: dict) -> "object":
    path = tmp_path / "features.pt"
    torch.save(payload, path)
    return path


def _cfg(**overrides) -> TrainConfig:
    values = dict(
        folds=3, epochs=2, seed=7, device="cpu", batch_size=8,
        hidden_dim=8, dilations=(1, 2), patience=2,
    )
    values.update(overrides)
    return TrainConfig(**values)


def test_payload_required_keys_enforced(tmp_path):
    """缺 features/mask/frame_y/lengths 任一键 → ValueError（带键名）。"""
    payload = _synthetic_payload()
    for key in ("features", "mask", "frame_y", "lengths"):
        broken = dict(payload)
        broken.pop(key)
        with pytest.raises(ValueError, match=key):
            load_feature_payload(_save(tmp_path, broken))


def test_payload_shape_mismatch_is_rejected(tmp_path):
    payload = _synthetic_payload()
    payload["lengths"] = payload["lengths"].clone()
    payload["lengths"][0] += 1          # Σlengths 不再等于 features 行数
    with pytest.raises(ValueError, match="lengths"):
        train_fold(load_feature_payload(_save(tmp_path, payload)), 0, _cfg())


def test_no_fullset_retrain_fold_averaging_used(tmp_path):
    """部署权重 = 折参数平均，每折只见过自己的训练侧，绝无全集重训。"""
    payload = load_feature_payload(_save(tmp_path, _synthetic_payload()))
    state, report = train_cv(payload, _cfg())

    assert report["folds_trained"] == 3
    assert len(report["fold_train_sizes"]) == 3
    assert all(size < N_WINDOWS for size in report["fold_train_sizes"]), (
        "a fold model saw every window: CV metrics and deployment weights would share data"
    )
    assert state, "deployment state_dict must not be empty"


def test_deployment_state_is_the_average_of_fold_states(monkeypatch, tmp_path):
    import drone_rescue.training.train as train_module

    payload = load_feature_payload(_save(tmp_path, _synthetic_payload()))
    collected: list[dict] = []
    original = train_module.train_fold

    def spy(payload_arg, fold_idx, cfg):
        state = original(payload_arg, fold_idx, cfg)
        collected.append(state)
        return state

    monkeypatch.setattr(train_module, "train_fold", spy)
    state, _report = train_module.train_cv(payload, _cfg())

    expected = average_fold_params(collected)
    assert set(state) == set(expected)
    for key, value in expected.items():
        assert torch.allclose(state[key], value), key


def test_averaged_params_equal_per_param_mean():
    first = {"w": torch.tensor([0.0, 2.0]), "b": torch.tensor([1.0, 3.0])}
    second = {"w": torch.tensor([2.0, 4.0]), "b": torch.tensor([3.0, 5.0])}
    averaged = average_fold_params([first, second])
    assert torch.allclose(averaged["w"], torch.tensor([1.0, 3.0]))
    assert torch.allclose(averaged["b"], torch.tensor([2.0, 4.0]))


def test_average_rejects_mismatched_state_dicts():
    with pytest.raises(ValueError):
        average_fold_params([
            {"w": torch.zeros(2)},
            {"w": torch.zeros(3)},
        ])
    with pytest.raises(ValueError):
        average_fold_params([])


def test_training_passes_mask_and_both_heads_to_the_loss(monkeypatch, tmp_path):
    import drone_rescue.training.train as train_module

    payload = load_feature_payload(_save(tmp_path, _synthetic_payload()))
    captured: dict = {}
    real = train_module.masked_multi_task_loss

    def spy(window_logits, frame_logits, mask, y_window, y_frame, **kwargs):
        captured["window_logits"] = tuple(window_logits.shape)
        captured["frame_logits"] = tuple(frame_logits.shape)
        captured["mask"] = tuple(mask.shape)
        captured["mask_dtype"] = mask.dtype
        captured["y_window"] = tuple(y_window.shape)
        captured["y_frame"] = tuple(y_frame.shape)
        captured["label_smoothing"] = kwargs.get("label_smoothing")
        return real(window_logits, frame_logits, mask, y_window, y_frame, **kwargs)

    monkeypatch.setattr(train_module, "masked_multi_task_loss", spy)
    train_fold(payload, 0, _cfg())

    # 两个头都进入损失：window 头给每条窗口一个 logit，frame 头给每个时间步一个。
    assert len(captured["window_logits"]) == 1
    assert len(captured["frame_logits"]) == 2
    assert captured["frame_logits"][1] == WINDOW
    assert captured["y_window"] == captured["window_logits"]
    assert captured["mask"] == (captured["window_logits"][0], WINDOW)
    assert captured["mask_dtype"] is torch.bool
    assert captured["y_frame"] == (captured["window_logits"][0], WINDOW)
    assert captured["label_smoothing"] == pytest.approx(0.05)


def test_short_track_training_masks_unseen_future_labels(monkeypatch):
    import drone_rescue.training.train as train_module

    payload = _synthetic_payload()
    payload["frame_y"] = torch.cat([
        torch.tensor([0] * (length - 1) + [i % 2])
        for i, length in enumerate(LENGTHS)
    ])
    real_loss = train_module.masked_multi_task_loss
    saw_short_prefix = False

    def spy(window_logits, frame_logits, mask, y_window, y_frame, **kwargs):
        nonlocal saw_short_prefix
        saw_short_prefix |= bool(torch.any(y_frame.bool() & ~mask))
        assert torch.equal(y_window, (y_frame.bool() & mask).any(dim=1).long())
        assert torch.all(mask.sum(dim=1) >= 2)
        return real_loss(window_logits, frame_logits, mask, y_window, y_frame, **kwargs)

    monkeypatch.setattr(train_module, "masked_multi_task_loss", spy)
    train_fold(payload, 0, _cfg(short_track_min=2, epochs=6, patience=6))
    assert saw_short_prefix


def test_train_cv_reports_finite_oof_scores(tmp_path):
    import math

    payload = load_feature_payload(_save(tmp_path, _synthetic_payload()))
    _state, report = train_cv(payload, _cfg())
    scores = report["oof_probabilities"]
    assert len(scores) == N_WINDOWS
    assert len(report["oof_labels"]) == N_WINDOWS
    assert len(report["oof_groups"]) == N_WINDOWS
    assert all(math.isfinite(score) for score in scores)
    assert all(0.0 <= score <= 1.0 for score in scores)


def test_train_cv_keeps_test_groups_out_of_all_folds(monkeypatch):
    import drone_rescue.training.train as train_module

    payload = _synthetic_payload()
    payload["splits"] = ["train", "val"] * 5 + ["test"] * 2
    original = train_module.train_fold

    def spy(train_payload, fold, config):
        assert set(train_payload["splits"]) == {"train", "val"}
        assert "g5" not in train_payload["track_ids"]
        return original(train_payload, fold, config)

    monkeypatch.setattr(train_module, "train_fold", spy)
    _, report = train_cv(payload, _cfg(epochs=1))
    assert "g5" not in report["fold_membership"]
    assert len(report["oof_probabilities"]) == 10
    assert len(payload["lengths"]) == 12


def test_train_cv_rejects_groups_that_cross_the_holdout_boundary():
    payload = _synthetic_payload()
    payload["splits"] = ["train"] * 11 + ["test"]
    with pytest.raises(ValueError, match="held-out source group"):
        train_cv(payload, _cfg())


def test_grouped_folds_keep_video_export_aliases_together():
    from drone_rescue.training.train import _assign_folds

    groups = ["video:incident_mp4", "video:incident_mp4_mp4", "other", "third"]
    fold = _assign_folds(groups, [1, 1, 0, 1], folds=2, seed=42)
    assert fold[groups[0]] == fold[groups[1]]


def test_device_index_string_is_accepted():
    from drone_rescue.training.train import _resolve_device

    assert _resolve_device("0").type in {"cuda", "cpu"}
    assert _resolve_device("cpu").type == "cpu"


def test_train_tcn_writes_deployable_checkpoint(tmp_path):
    from drone_rescue.temporal.tcn import load_tcn_checkpoint

    payload_path = _save(tmp_path, _synthetic_payload())
    weights = tmp_path / "tcn.pth"
    metrics_path = tmp_path / "metrics.json"
    report = train_tcn(
        payload_path, weights, metrics_path,
        epochs=2, folds=3, seed=7, device="cpu", dilations=(1, 2),
    )
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    for key in (
        "state_dict", "dilations", "window", "feature_dim", "temperature",
        "calibrated_threshold", "use_tcn", "cv_metrics", "min_length",
    ):
        assert key in checkpoint, key
    assert tuple(checkpoint["dilations"]) == (1, 2)
    assert checkpoint["min_length"] == 4
    assert checkpoint["calibrated_threshold"] is None
    assert checkpoint["use_tcn"] is False
    assert 0 < checkpoint["temperature"] <= 20
    model, loaded = load_tcn_checkpoint(weights, device="cpu")
    logits, frame_logits = model(
        torch.zeros(2, loaded["window"], loaded["feature_dim"]),
        torch.ones(2, loaded["window"], dtype=torch.bool),
    )
    assert logits.shape == (2, 2)
    assert frame_logits.shape == (2, loaded["window"], 2)

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert payload["protocol"]["aggregation"] == "fold_param_average"
    assert payload["protocol"]["independent_holdout"] is False
    assert len(payload["oof"]["probabilities"]) == N_WINDOWS
    assert report["folds_trained"] == 3
