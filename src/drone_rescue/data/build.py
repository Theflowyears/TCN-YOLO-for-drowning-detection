"""从标注帧构建 TCN 训练 payload（Task 6；C-9 变长安全链路）。

链路：AnnotatedFrame → build_tracklets（真实帧号计龄）→ make_windows（真实长度 +
任意帧溺水标签）→ build_payload（紧凑 features + mask + frame_y + lengths）。
外观特征可选；无外观时 D 仅含运动学 8 维。
"""
from __future__ import annotations

from collections import Counter, defaultdict

from drone_rescue.data.manifest import source_group_identity
from drone_rescue.temporal.features import build_payload
from drone_rescue.temporal.windows import make_windows
from drone_rescue.tracking.tracklets import build_tracklets


def build_payload_from_frames(
    frames,
    window: int = 16,
    stride: int = 8,
    min_frames: int = 4,
    appearance=None,
) -> tuple[dict, list, dict]:
    """``appearance`` 可为 None / Mapping / Callable，或字符串 "mobilenet"。"""
    if not frames:
        raise ValueError("no annotated frames")

    splits_by_group: dict[str, set[str]] = defaultdict(set)
    for frame in frames:
        splits_by_group[source_group_identity(frame.source_group)].add(frame.split)
    conflicting = sorted(
        group for group, splits in splits_by_group.items() if len(splits) > 1
    )
    if conflicting:
        raise ValueError(
            "source groups span multiple splits (leakage risk): "
            + ", ".join(conflicting[:5])
        )

    tracklets = build_tracklets(
        frames, iou_threshold=0.15, max_gap=3, min_frames=min_frames
    )
    windows = [
        window_item
        for tracklet in tracklets
        for window_item in make_windows(tracklet, window=window, stride=stride)
    ]
    if not windows:
        raise ValueError("no temporal windows were built")

    if appearance == "mobilenet":
        from drone_rescue.temporal.appearance import (
            crop_key,
            extract_appearance_lookup,
        )

        lookup = extract_appearance_lookup(windows)

        def appearance_provider(window_item, index):
            return lookup[crop_key(window_item.samples[index])]

        appearance = appearance_provider
    elif isinstance(appearance, str):
        raise ValueError(f"unknown appearance extractor: {appearance!r}")

    payload = build_payload(windows, appearance=appearance)
    import torch

    for key in ("features", "mask", "frame_y", "lengths", "labels"):
        payload[key] = torch.as_tensor(payload[key])
    payload["groups"] = [item.source_group for item in windows]
    payload["splits"] = [item.split for item in windows]
    payload["track_ids"] = [item.track_id for item in windows]
    payload["window"] = int(window)

    lengths = [item.length for item in windows]
    summary = {
        "groups": len(splits_by_group),
        "tracks": len(tracklets),
        "windows": len(windows),
        "window": int(window),
        "stride": int(stride),
        "min_frames": int(min_frames),
        "feature_dim": int(payload["features"].shape[1]),
        "length_histogram": {str(k): v for k, v in sorted(Counter(lengths).items())},
        "masked_windows": sum(1 for length in lengths if length < window),
        "label_windows": {
            str(k): v for k, v in sorted(Counter(int(v) for v in payload["labels"]).items())
        },
        "split_windows": dict(
            sorted(Counter(item.split for item in windows).items())
        ),
    }
    return payload, windows, summary


def subset_payload(payload: dict, splits) -> dict:
    """按窗口 split 过滤 payload（features 紧凑行同步切片）。"""
    keep = set(splits)
    indices = [
        index for index, split in enumerate(payload["splits"]) if split in keep
    ]
    lengths = [int(value) for value in payload["lengths"].tolist()]
    offsets = []
    cursor = 0
    for length in lengths:
        offsets.append(cursor)
        cursor += length
    rows = []
    for index in indices:
        rows.extend(range(offsets[index], offsets[index] + lengths[index]))
    subset = dict(payload)
    subset["features"] = payload["features"][rows]
    subset["frame_y"] = payload["frame_y"][rows]
    for key in ("mask", "lengths", "labels"):
        if key in payload:
            subset[key] = payload[key][indices]
    for key in ("groups", "splits", "track_ids", "views", "source_sha256", "frame_ids", "sample_kind"):
        if key in payload:
            subset[key] = [payload[key][index] for index in indices]
    return subset


def concat_payloads(payloads: list[dict]) -> dict:
    """拼接多个 payload（window / feature_dim 必须一致）。"""
    import torch

    if not payloads:
        raise ValueError("concat_payloads needs at least one payload")
    window = int(payloads[0]["window"])
    endpoint = payloads[0].get("label_mode") == "endpoint_v3"
    if any((p.get("label_mode") == "endpoint_v3") != endpoint for p in payloads):
        raise ValueError("cannot mix endpoint and any-frame targets")
    feature_dim = int(payloads[0]["features"].shape[1])
    for payload in payloads[1:]:
        if int(payload["window"]) != window:
            raise ValueError("payloads have different window sizes")
        if int(payload["features"].shape[1]) != feature_dim:
            raise ValueError("payloads have different feature dimensions")
    merged = {
        "features": torch.cat([payload["features"] for payload in payloads]),
        "mask": torch.cat([payload["mask"] for payload in payloads]),
        "frame_y": torch.cat([payload["frame_y"] for payload in payloads]),
        "lengths": torch.cat([payload["lengths"] for payload in payloads]),
        "labels": torch.cat([payload["labels"] for payload in payloads]),
        "groups": [group for payload in payloads for group in payload["groups"]],
        "splits": [split for payload in payloads for split in payload["splits"]],
        "track_ids": [
            track for payload in payloads for track in payload.get("track_ids", [])
        ],
        "window": window,
        "feature_dim": feature_dim,
    }
    if endpoint:
        merged["label_mode"] = "endpoint_v3"
        if len({p.get("feature_profile") for p in payloads}) != 1:
            raise ValueError("incompatible motion profiles")
        merged["feature_profile"] = payloads[0].get("feature_profile")
        for key in ("views", "source_sha256", "frame_ids", "sample_kind", "track_ids"):
            if any(len(p.get(key, [])) != len(p["lengths"]) for p in payloads):
                raise ValueError(f"incomplete V3 window lineage: {key}")
            merged[key] = [value for p in payloads for value in p[key]]
    return merged
