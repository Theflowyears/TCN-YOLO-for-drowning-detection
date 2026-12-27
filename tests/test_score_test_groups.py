"""records.json 的正确形状：只含 test 组、分数越高越好、逐组配对。

位置（probs 数组的下标）与绝对行号（payload 的 groups/labels 下标）是两套坐标系，
本文件的 fixture 刻意让它们不可混淆：test 行落在非相邻的绝对行 1/4/7，而位置 0/1/2
对应的绝对行 0/1/2 属于三个不同的组、标签也不同；概率也刻意不做镜像对称
（旧 fixture 里 mll([0.9],[1]) == mll([0.1],[0])，连数值断言都看不出错）。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_test_groups.py"

# 与 _payload() 的 test 行（绝对行 1/4/7，即位置 0/1/2）平行的一维概率，
# 顺序 = indices 的顺序，不是绝对行号的顺序。
BASELINE_PROBS = np.array([0.70, 0.40, 0.20])
CANDIDATE_PROBS = np.array([0.95, 0.15, 0.60])
TEST_ROWS = [1, 4, 7]


def _load():
    spec = importlib.util.spec_from_file_location("stg", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _payload():
    """8 行、3 个 test 行；组名与标签在两套坐标系下取值互不相同。

    绝对行:        0              1        2           3           4        5
    splits:    train           test      train       train       test     train
    groups:  train-only         a        middle      middle        b     train-only
    labels:        0            1           1           1         0          0

    绝对行 6/7: middle / test / video:a / label 1 —— video:a 的两个窗口在绝对行
    1 与 7（不相邻），位置则是 0 与 2。
    """
    return {
        "features": torch.zeros(8, 4, dtype=torch.float32),
        "mask": torch.ones(4, 2, dtype=torch.bool),
        "frame_y": torch.zeros(8, dtype=torch.long),
        "lengths": torch.tensor([2, 2, 2, 2]),
        "labels": torch.tensor([0, 1, 1, 1, 0, 0, 1, 1]),
        "groups": [
            "video:trainonly", "video:a", "video:middle", "video:middle",
            "video:b", "video:trainonly", "video:middle", "video:a",
        ],
        "splits": [
            "train", "test", "train", "train", "test", "train", "train", "test",
        ],
        "track_ids": [f"t{row}" for row in range(8)],
        "window": 2,
    }


def test_only_test_rows_are_selected():
    module = _load()
    assert module.test_indices(_payload()) == TEST_ROWS


def test_records_pair_baseline_and_candidate_per_group():
    """逐组数值必须精确对上：分数用 log 手算，不经过被测函数。

    video:a = 绝对行 1/7 → 位置 0/2，标签 [1, 1]，baseline 概率 [0.70, 0.20]：
        (ln 0.70 + ln 0.20) / 2 = (-0.3566749439 - 1.6094379124) / 2 = -0.9830564282
        (ln 0.95 + ln 0.60) / 2 = (-0.0512932944 - 0.5108256238) / 2 = -0.2810594591
    video:b = 绝对行 4 → 位置 1，标签 [0]，baseline 概率 0.40（candidate 0.15）：
        ln(1 - 0.40) = ln 0.60 = -0.5108256238
        ln(1 - 0.15) = ln 0.85 = -0.1625189295
    把 groups/labels 按位置取（而不是按绝对行）会改组名与标签，按绝对行取 probs
    （而不是按位置）会直接 IndexError —— 三种错位都在这里暴露。
    """
    module = _load()
    records = module.group_records(
        _payload(), BASELINE_PROBS, CANDIDATE_PROBS, indices=TEST_ROWS
    )
    assert records == [
        {
            "group": "video:a",
            "baseline": pytest.approx(-0.9830564281864164),
            "candidate": pytest.approx(-0.28105945907677066),
            "windows": 2,
        },
        {
            "group": "video:b",
            "baseline": pytest.approx(-0.5108256237659907),
            "candidate": pytest.approx(-0.16251892949777494),
            "windows": 1,
        },
    ]


def test_probs_are_positional_labels_and_groups_are_absolute_rows():
    """indices 是 range(3) 的乱序版本 [2, 0, 1]：两套下标都不越界，只有数值能分辨。

    绝对行 0/1/2：组 x / y / x，标签 1 / 0 / 1。打分顺序（= probs 的顺序）是
    [2, 0, 1]，所以位置 0/1/2 对应绝对行 2/0/1：
        video:x = 位置 0、1（绝对行 2、0），标签 [1, 1]，baseline 概率 [0.80, 0.30]
            (ln 0.80 + ln 0.30) / 2 = (-0.2231435513 - 1.2039728043) / 2
                                     = -0.7135581778
            candidate 概率 [0.45, 0.90]：
            (ln 0.45 + ln 0.90) / 2 = (-0.7985076962 - 0.1053605157) / 2
                                     = -0.4519341059
        video:y = 位置 2（绝对行 1），标签 [0]，baseline 概率 0.60：
            ln(1 - 0.60) = ln 0.40 = -0.9162907319
            candidate 0.25：ln(1 - 0.25) = ln 0.75 = -0.2876820725
    若 probs 改按绝对行下标取，video:x 变成 (ln 0.60 + ln 0.80) / 2 = -0.3669845875、
    video:y 变成 ln(1 - 0.30) = -0.3566749439 —— 不报错但数值全错，正是这条测试的用途。
    """
    module = _load()
    payload = {
        "features": torch.zeros(3, 4, dtype=torch.float32),
        "mask": torch.ones(2, 2, dtype=torch.bool),
        "frame_y": torch.zeros(3, dtype=torch.long),
        "lengths": torch.tensor([2, 2]),
        "labels": torch.tensor([1, 0, 1]),
        "groups": ["video:x", "video:y", "video:x"],
        "splits": ["test", "test", "test"],
        "track_ids": ["t0", "t1", "t2"],
        "window": 2,
    }
    records = module.group_records(
        payload,
        np.array([0.80, 0.30, 0.60]),
        np.array([0.45, 0.90, 0.25]),
        indices=[2, 0, 1],
    )
    assert records == [
        {
            "group": "video:x",
            "baseline": pytest.approx(-0.7135581778200729),
            "candidate": pytest.approx(-0.4519341059377989),
            "windows": 2,
        },
        {
            "group": "video:y",
            "baseline": pytest.approx(-0.916290731874155),
            "candidate": pytest.approx(-0.2876820724517809),
            "windows": 1,
        },
    ]


def test_higher_is_better_for_correct_predictions():
    module = _load()
    assert module.mean_log_likelihood(np.array([0.9]), [1]) > \
        module.mean_log_likelihood(np.array([0.1]), [1])


def test_mismatched_row_count_is_rejected():
    module = _load()
    with pytest.raises(ValueError, match="row count"):
        module.group_records(_payload(), np.array([0.5]), np.array([0.5]),
                             indices=TEST_ROWS)


def test_non_finite_score_fails_loudly_with_group_and_value():
    """NaN/inf 绝不能进 records：json.dumps 会写出裸 NaN，bootstrap 被静默污染。"""
    module = _load()
    poisoned = np.array([float("nan"), 0.40, 0.20])
    with pytest.raises(ValueError, match=r"video:a.*nan|nan.*video:a"):
        module.group_records(_payload(), poisoned, CANDIDATE_PROBS, indices=TEST_ROWS)
    with pytest.raises(ValueError, match="non-finite"):
        module.group_records(_payload(), BASELINE_PROBS,
                             np.array([float("inf"), 0.15, 0.60]), indices=TEST_ROWS)
    with pytest.raises(ValueError, match="non-finite"):
        module.mean_log_likelihood(np.array([float("nan")]), [1])


def test_probability_outside_unit_interval_is_rejected():
    module = _load()
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        module.group_records(_payload(), np.array([1.5, 0.40, 0.20]),
                             CANDIDATE_PROBS, indices=TEST_ROWS)
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        module.mean_log_likelihood(np.array([-0.2]), [0])


def test_label_outside_zero_one_is_rejected():
    """labels 不能盲转 int：2 会算出无意义的分数，0.5 会被静默截断成 0。"""
    module = _load()
    bad_label = _payload()
    bad_label["labels"] = torch.tensor([0, 2, 1, 1, 0, 0, 1, 1])
    with pytest.raises(ValueError, match=r"label 2\.0"):
        module.group_records(bad_label, BASELINE_PROBS, CANDIDATE_PROBS,
                             indices=TEST_ROWS)
    truncated = _payload()
    truncated["labels"] = torch.tensor([0, 0.5, 1, 1, 0, 0, 1, 1], dtype=torch.float32)
    with pytest.raises(ValueError, match=r"label 0\.5"):
        module.group_records(truncated, BASELINE_PROBS, CANDIDATE_PROBS,
                             indices=TEST_ROWS)
