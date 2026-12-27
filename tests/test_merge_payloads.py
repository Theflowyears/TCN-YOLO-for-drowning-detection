# tests/test_merge_payloads.py
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "merge_tcn_payloads.py"


def _load():
    spec = importlib.util.spec_from_file_location("mtp", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_payload(tmp_path, name: str, groups: list[str], splits=None):
    """落一份最小可用 payload（每组 1 窗、长 2、feature_dim 3），纯合成数据。"""
    path = tmp_path / name
    n = len(groups)
    torch.save(
        {
            "features": torch.zeros(2 * n, 3, dtype=torch.float32),
            "mask": torch.ones(n, 2, dtype=torch.bool),
            "frame_y": torch.zeros(2 * n, dtype=torch.long),
            "lengths": torch.tensor([2] * n, dtype=torch.long),
            "labels": torch.tensor([0] * n, dtype=torch.long),
            "groups": list(groups),
            "splits": list(splits or ["train"] * n),
            "track_ids": [f"t{i}" for i in range(n)],
            "window": 2,
        },
        path,
    )
    return path


def test_source_groups_must_not_collide(tmp_path):
    module = _load()
    with pytest.raises(ValueError, match="duplicate"):
        module.check_namespaces(["sd:s0:r0", "video:a"], ["sd:s0:r0", "video:b"])


def test_namespaces_pass_when_disjoint():
    module = _load()
    module.check_namespaces(["sd:s0:r0"], ["video:a"])


def test_non_adjacent_parts_must_not_collide(tmp_path, monkeypatch):
    """第 1 份与第 3 份冲突也必须拦住。

    brief 的 `zip(subsets, subsets[1:])` 只比相邻两份：a↔b 通过、b↔c 通过，
    a 与 c 的同名组就被静默合并了 —— 而"静默合并两折"正是这个闸门存在的理由。
    本用例走完整 main()，覆盖的是循环本身，不是 check_namespaces。
    """
    module = _load()
    first = _synthetic_payload(tmp_path, "a.pt", ["video:x", "video:y"])
    second = _synthetic_payload(tmp_path, "b.pt", ["video:z"])
    third = _synthetic_payload(tmp_path, "c.pt", ["video:x"])  # 只和第 1 份冲突
    out = tmp_path / "merged.pt"
    monkeypatch.setattr(
        sys, "argv",
        ["merge_tcn_payloads.py", "--parts", str(first), str(second), str(third),
         "--out", str(out)],
    )
    with pytest.raises(ValueError, match="duplicate"):
        module.main()
    assert not out.exists()


def test_test_split_is_refused(tmp_path, monkeypatch):
    """--splits 出现 test 必须硬失败：test 行进了训练 payload 就是不可逆泄漏，

    且 scripts/train_tcn.py 完全不读 payload 的 splits 字段，下游没有任何环节
    会发现。用一份不存在的 --parts 路径证明闸门在读写任何 payload 之前就落下。
    """
    module = _load()
    out = tmp_path / "merged.pt"
    monkeypatch.setattr(
        sys, "argv",
        ["merge_tcn_payloads.py", "--parts", str(tmp_path / "nope.pt"),
         "--out", str(out), "--splits", "train,val,test"],
    )
    with pytest.raises(ValueError, match="refusing to merge"):
        module.main()
    assert not out.exists()


def test_default_splits_still_merge(tmp_path, monkeypatch):
    """反向对照：默认 train,val 下 3 份互不相交的 payload 应当正常合并。"""
    module = _load()
    parts = [
        _synthetic_payload(tmp_path, "p0.pt", ["video:a"]),
        _synthetic_payload(tmp_path, "p1.pt", ["video:b"]),
        _synthetic_payload(tmp_path, "p2.pt", ["video:c"]),
    ]
    out = tmp_path / "merged.pt"
    argv = ["merge_tcn_payloads.py", "--parts", *[str(p) for p in parts],
            "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    merged = torch.load(out, map_location="cpu", weights_only=True)
    assert merged["groups"] == ["video:a", "video:b", "video:c"]
    assert len(merged["labels"]) == 3

