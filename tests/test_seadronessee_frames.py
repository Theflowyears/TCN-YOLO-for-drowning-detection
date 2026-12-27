"""SeaDronesSee 适配器：类别映射、run 切段、train-only 纪律。"""
from __future__ import annotations

import json
import shutil

import pytest
import yaml

from drone_rescue.data.seadronessee import (
    load_seadronessee_frames,
    read_swimmer_class,
    require_license_record,
    split_frame_runs,
)


def test_read_swimmer_class_from_dict_names(seadronessee_mirror, tmp_path):
    seadronessee_mirror(tmp_path, [1, 2])
    assert read_swimmer_class(tmp_path / "data" / "data.yaml") == 0


def test_missing_swimmer_class_raises(seadronessee_mirror, tmp_path):
    seadronessee_mirror(tmp_path, [1, 2])
    bad = tmp_path / "data" / "data.yaml"
    bad.write_text(yaml.safe_dump({"nc": 2, "names": {0: "boat", 1: "buoy"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="swimmer"):
        read_swimmer_class(bad)


def test_swimmer_id_outside_project_range_raises(seadronessee_mirror, tmp_path):
    """某个镜像变体把 swimmer 放到 id 3：parse_label_file(num_classes=3) 会静默丢弃
    每一个 swimmer 框，用户只会收到误导性的"no swimmer frames"——必须当类别契约错误抛出，
    而不是返回空帧（REQUIREMENTS C-6 同一 bug 家族）。"""
    seadronessee_mirror(tmp_path, [1, 2, 3, 4])
    bad = tmp_path / "data" / "data.yaml"
    bad.write_text(
        yaml.safe_dump({"nc": 4, "names": {0: "boat", 1: "buoy", 2: "jetski", 3: "swimmer"}},
                       sort_keys=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside the project"):
        read_swimmer_class(bad)
    with pytest.raises(ValueError, match="outside the project"):
        load_seadronessee_frames(tmp_path, min_run=4)


def test_class_table_nc_must_agree_with_table_length(seadronessee_mirror, tmp_path):
    """声明的 nc 与类表长度不符 = 类表被截断/漂移：spec §4 要求校验 nc，越界类别会被
    parse_label_file 悄悄丢掉，必须在读类表这一步就报错。"""
    seadronessee_mirror(tmp_path, [1, 2])
    bad = tmp_path / "data" / "data.yaml"
    bad.write_text(yaml.safe_dump({"nc": 5, "names": {0: "swimmer", 1: "boat"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="nc"):
        read_swimmer_class(bad)


def test_non_swimmer_boxes_are_dropped(seadronessee_mirror, tmp_path):
    seadronessee_mirror(tmp_path, [10, 11, 12, 13], classes=(0, 1, 4))
    frames = load_seadronessee_frames(tmp_path, min_run=4)
    assert frames
    for frame in frames:
        assert {d.class_id for d in frame.detections} == {0}


def test_frame_gap_opens_a_new_run_and_group(seadronessee_mirror, tmp_path):
    seadronessee_mirror(tmp_path, [100, 101, 102, 103, 104, 500, 501, 502, 503])
    frames = load_seadronessee_frames(tmp_path, max_gap=2, min_run=4)
    assert sorted({f.source_group for f in frames}) == [
        "sd:shard_000:run000", "sd:shard_000:run001"]
    assert [f.frame_index for f in frames if f.source_group.endswith("run000")] == [
        100, 101, 102, 103, 104]


def test_runs_shorter_than_min_run_are_dropped(seadronessee_mirror, tmp_path):
    seadronessee_mirror(tmp_path, [1, 2, 3, 4, 900])
    assert [f.frame_index for f in load_seadronessee_frames(tmp_path, min_run=4)] == [1, 2, 3, 4]


def test_frame_without_any_swimmer_box_is_dropped(seadronessee_mirror, tmp_path):
    seadronessee_mirror(tmp_path, [1, 2, 3, 4], classes=(1,))
    assert load_seadronessee_frames(tmp_path, min_run=4) == []


def test_non_train_split_is_rejected(seadronessee_mirror, tmp_path):
    seadronessee_mirror(tmp_path, list(range(1, 21)))
    # 镜像自带 val 目录时也要拒绝：缺目录只会抛 FileNotFoundError，证明不了闸门本身。
    for kind in ("images", "labels"):
        shutil.copytree(tmp_path / "data" / kind / "train", tmp_path / "data" / kind / "val")

    with pytest.raises(ValueError, match="only accepts split='train'") as excinfo:
        load_seadronessee_frames(tmp_path, split="val")
    assert "镜像自带的 val 一律不导入" in str(excinfo.value)
    with pytest.raises(ValueError, match="only accepts split='train'"):
        load_seadronessee_frames(tmp_path, split="test")


def test_every_frame_is_marked_train(seadronessee_mirror, tmp_path):
    seadronessee_mirror(tmp_path, list(range(1, 21)))
    for frame in load_seadronessee_frames(tmp_path, min_run=4):
        assert frame.split == "train"


def test_frame_key_is_unique_across_shards(seadronessee_mirror, tmp_path):
    seadronessee_mirror(tmp_path, list(range(1, 21)), shard="shard_000")
    seadronessee_mirror(tmp_path, list(range(1, 21)), shard="shard_001")
    frames = (load_seadronessee_frames(tmp_path, shard="shard_000", min_run=4)
              + load_seadronessee_frames(tmp_path, shard="shard_001", min_run=4))
    assert len({f.frame_key for f in frames}) == len(frames)
    assert len({f.source_group for f in frames}) == 2


def test_split_frame_runs_is_order_independent():
    assert split_frame_runs([5, 1, 2, 3, 40, 41], max_gap=2) == [[1, 2, 3, 5], [40, 41]]


def test_license_record_required(tmp_path):
    path = tmp_path / "source_licenses.jsonl"
    path.write_text(
        json.dumps({"name": "SeaDronesSee", "license": "cc0-1.0",
                    "allowed_use": "train-only negatives"}) + "\n",
        encoding="utf-8",
    )
    assert require_license_record(path, "SeaDronesSee")["license"] == "cc0-1.0"
    with pytest.raises(ValueError, match="license"):
        require_license_record(path, "does-not-exist")


def test_unlicensed_only_match_raises(tmp_path):
    """建端许可闸门必须真校验 license 字段：只有 unlicensed 行的登记簿必须抛错，
    否则它就是装饰而非闸门（下载侧 check_license 已严，建端不能松）。"""
    path = tmp_path / "source_licenses.jsonl"
    path.write_text(
        json.dumps({"name": "SeaDronesSee", "license": "unlicensed",
                    "allowed_use": "train-only negatives"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not in"):
        require_license_record(path, "SeaDronesSee")


def test_record_without_allowed_use_raises(tmp_path):
    """许可合法但缺 allowed_use 也不放行：spec §3.1 要求许可先行且用途可溯。"""
    path = tmp_path / "source_licenses.jsonl"
    path.write_text(json.dumps({"name": "SeaDronesSee", "license": "cc0-1.0"}) + "\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="allowed_use"):
        require_license_record(path, "SeaDronesSee")


def test_last_matching_record_wins(tmp_path):
    """同名多行取最后一行（追加式登记簿里最后一条 = 最新）：早先的坏行不能盖住新行。"""
    path = tmp_path / "source_licenses.jsonl"
    path.write_text(
        json.dumps({"name": "SeaDronesSee", "license": "unlicensed",
                    "allowed_use": "junk", "marker": "old"}) + "\n"
        + json.dumps({"name": "SeaDronesSee", "license": "cc0-1.0",
                      "allowed_use": "train-only negatives", "marker": "new"}) + "\n",
        encoding="utf-8",
    )
    assert require_license_record(path, "SeaDronesSee")["marker"] == "new"


def test_last_record_governs_even_if_bad(tmp_path):
    """最后一行才是当前事实：若最新登记退化为非法许可，不能回退去信旧行。"""
    path = tmp_path / "source_licenses.jsonl"
    path.write_text(
        json.dumps({"name": "SeaDronesSee", "license": "cc0-1.0",
                    "allowed_use": "train-only negatives", "marker": "old"}) + "\n"
        + json.dumps({"name": "SeaDronesSee", "license": "unlicensed",
                      "allowed_use": "train-only negatives", "marker": "new"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not in"):
        require_license_record(path, "SeaDronesSee")


def test_missing_license_registry_raises(tmp_path):
    with pytest.raises(ValueError, match="missing license registry") as excinfo:
        require_license_record(tmp_path / "absent" / "source_licenses.jsonl", "SeaDronesSee")
    assert "source_licenses.jsonl" in str(excinfo.value)
