"""SeaDronesSee 镜像：许可闸门、文件配对与下载完整性闸门。

下载壳全部用假 session 驱动，不触网。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import requests

from drone_rescue.data.seadronessee import split_frame_runs
from drone_rescue.data.seadronessee_source import (
    ALLOWED_LICENSES,
    check_license,
    plan_config_paths,
    plan_file_pairs,
)


def _load_downloader():
    path = (
        Path(__file__).resolve().parents[1] / "scripts" / "download_seadronessee.py"
    )
    spec = importlib.util.spec_from_file_location("download_seadronessee", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


downloader = _load_downloader()


class _Response:
    def __init__(self, *, json_data=None, headers=None, content=b""):
        self._json_data = json_data
        self.headers = dict(headers or {})
        self.content = content

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._json_data


class _Session:
    """假传输：按顺序吐预置响应，或恒抛网络错误（绝不触网）。"""

    def __init__(self, responses=(), error: Exception | None = None):
        self._responses = list(responses)
        self._error = error

    def get(self, url, **_kwargs):
        if self._error is not None:
            raise self._error
        return self._responses.pop(0)


def _page(count: int | None = None) -> list[dict]:
    n = downloader.PAGE_LIMIT if count is None else count
    return [
        {"path": f"data/images/train/shard_000/{i}.jpg"} for i in range(n)
    ]


def _tree(indices, *, with_labels=True, shard="shard_000", split="train"):
    paths = [f"data/images/{split}/{shard}/{i}.jpg" for i in indices]
    if with_labels:
        paths += [f"data/labels/{split}/{shard}/{i}.txt" for i in indices]
    return [{"path": p} for p in paths]


def test_plan_file_pairs_each_image_with_its_label():
    pairs = plan_file_pairs(_tree([100, 101, 102]), shard="shard_000")
    assert pairs == [
        ("data/images/train/shard_000/100.jpg", "data/labels/train/shard_000/100.txt"),
        ("data/images/train/shard_000/101.jpg", "data/labels/train/shard_000/101.txt"),
        ("data/images/train/shard_000/102.jpg", "data/labels/train/shard_000/102.txt"),
    ]


def test_image_without_matching_label_is_not_paired():
    tree = [{"path": "data/images/train/shard_000/1.jpg"},
            {"path": "data/images/train/shard_000/2.jpg"},
            {"path": "data/labels/train/shard_000/2.txt"}]
    assert plan_file_pairs(tree, shard="shard_000") == [
        ("data/images/train/shard_000/2.jpg", "data/labels/train/shard_000/2.txt")
    ]


def test_other_shards_are_not_pulled_in():
    tree = _tree([1, 2], shard="shard_001")
    assert plan_file_pairs(tree, shard="shard_000") == []


def test_non_cc_license_is_rejected():
    with pytest.raises(ValueError, match="license"):
        check_license({"cardData": {"license": "other"}})


def test_cc0_is_allowed():
    assert check_license({"cardData": {"license": "cc0-1.0"}}) == "cc0-1.0"
    assert "cc0-1.0" in ALLOWED_LICENSES


def test_fetch_tree_follows_the_next_cursor_to_the_end():
    cursor = "https://huggingface.co/api/datasets/dronefreak/SeaDronesSee/tree/main?cursor=2"
    session = _Session([
        _Response(json_data=_page(), headers={"Link": f'<{cursor}>; rel="next"'}),
        _Response(json_data=_page(3)),
    ])
    tree = downloader.fetch_tree(session, "http://proxy.invalid")
    assert len(tree) == downloader.PAGE_LIMIT + 3


def test_fetch_tree_raises_on_full_page_without_next_cursor():
    """满页无游标 = 截断；--limit 0 时绝不能安静地少拉半棵树还退 0。"""
    session = _Session([_Response(json_data=_page())])
    with pytest.raises(SystemExit, match="truncated"):
        downloader.fetch_tree(session, "http://proxy.invalid")


def test_fetch_tree_raises_when_link_header_format_drifts():
    """rel=next 未加引号：老代码会停在第一页，现在必须报错而不是少下载。"""
    session = _Session([
        _Response(
            json_data=_page(),
            headers={"Link": "<https://huggingface.co/api/tree?cursor=2>; rel=next"},
        )
    ])
    with pytest.raises(SystemExit, match="truncated"):
        downloader.fetch_tree(session, "http://proxy.invalid")


def test_fetch_tree_raises_on_a_non_list_page():
    session = _Session([_Response(json_data={"error": "invalid limit"})])
    with pytest.raises(SystemExit, match="expected list"):
        downloader.fetch_tree(session, "http://proxy.invalid")


def test_failed_files_make_the_run_exit_nonzero(tmp_path: Path):
    paths = [
        "data/images/train/shard_000/1.jpg",
        "data/labels/train/shard_000/1.txt",
    ]
    session = _Session(error=requests.exceptions.ConnectionError("proxy down"))
    result = downloader.fetch(paths, tmp_path, "http://proxy.invalid", session)
    assert len(result["failed"]) == 2
    assert result["written"] == result["resumed"] == 0
    with pytest.raises(SystemExit, match=r"incomplete.*failed=2"):
        downloader.assert_download_complete(result, len(paths), shard="shard_000")


def test_resumed_plus_written_clears_the_gate(tmp_path: Path):
    paths = [
        "data/images/train/shard_000/1.jpg",
        "data/labels/train/shard_000/1.txt",
    ]
    session = _Session([_Response(content=b"\xff\xd8jpeg bytes"), _Response(content=b"0 1 1 1 1")])
    result = downloader.fetch(paths, tmp_path, "http://proxy.invalid", session)
    assert result["failed"] == []
    assert (tmp_path / paths[0]).read_bytes() == b"\xff\xd8jpeg bytes"
    downloader.assert_download_complete(result, len(paths), shard="shard_000")
    resumed = downloader.fetch(paths, tmp_path, "http://proxy.invalid", _Session([]))
    assert resumed == {"written": 0, "resumed": 2, "failed": []}
    downloader.assert_download_complete(resumed, len(paths), shard="shard_000")


def test_corrupt_cached_jpeg_is_refetched_not_resumed(tmp_path: Path):
    """断点续传只信"内容像不像"：130 字节 Git-LFS 指针/HTML 错误页曾被 size>0 放行
    （本分支亲历过该失败），续传时按 JPEG 魔数复核，不合格一律重取、计入 written。"""
    rel = "data/images/train/shard_000/1.jpg"
    (tmp_path / "data" / "images" / "train" / "shard_000").mkdir(parents=True)
    pointer = (b"version https://git-lfs.github.com/spec/v1\n"
               b"oid sha256:0000000000000000000000000000000000000000000000000000000000000000\n"
               b"size 130\n")
    (tmp_path / rel).write_bytes(pointer)
    assert (tmp_path / rel).stat().st_size > 0
    session = _Session([_Response(content=b"\xff\xd8real jpeg")])
    result = downloader.fetch([rel], tmp_path, "http://proxy.invalid", session)
    assert result == {"written": 1, "resumed": 0, "failed": []}
    assert (tmp_path / rel).read_bytes() == b"\xff\xd8real jpeg"


def test_corrupt_cached_label_txt_is_refetched(tmp_path: Path):
    """标签缓存非空但无数字字段（HTML 502 体、代理错页）：与坏图同罪，必须重取。"""
    rel = "data/labels/train/shard_000/1.txt"
    (tmp_path / "data" / "labels" / "train" / "shard_000").mkdir(parents=True)
    (tmp_path / rel).write_text("<!DOCTYPE html><html>502 Bad Gateway</html>", encoding="utf-8")
    session = _Session([_Response(content=b"0 0.30 0.40 0.10 0.20")])
    result = downloader.fetch([rel], tmp_path, "http://proxy.invalid", session)
    assert result == {"written": 1, "resumed": 0, "failed": []}
    assert (tmp_path / rel).read_text(encoding="utf-8") == "0 0.30 0.40 0.10 0.20"


def test_unaccounted_paths_make_the_run_exit_nonzero():
    result = {"written": 2, "resumed": 1, "failed": []}
    with pytest.raises(SystemExit, match="unaccounted=1"):
        downloader.assert_download_complete(result, 4, shard="shard_000")


def test_plan_config_paths_includes_the_class_table():
    """Ruling-7：建端靠 data/data.yaml 从源头解析 swimmer 类别，不许本地硬编码。"""
    tree = _tree([1, 2]) + [{"path": "data/data.yaml"}]
    assert plan_config_paths(tree) == ["data/data.yaml"]


def test_plan_config_paths_is_lazy_when_tree_lacks_it():
    """树里没有就不加：否则 404 会击穿退出码闸门。"""
    assert plan_config_paths(_tree([1, 2])) == []


def test_plan_rel_paths_keep_the_class_table_under_a_pair_limit():
    """--limit 只切配对；类表路径必须在且排最前（fetch 的 resume 逻辑天然幂等）。"""
    tree = _tree([1, 2, 3]) + [{"path": "data/data.yaml"}]
    pairs = plan_file_pairs(tree, shard="shard_000")
    rel = downloader.plan_rel_paths(tree, pairs[:1])
    assert rel == [
        "data/data.yaml",
        "data/images/train/shard_000/1.jpg",
        "data/labels/train/shard_000/1.txt",
    ]


def test_class_table_resumes_like_any_other_path(tmp_path: Path):
    """首次写入、二次 resumed：与既有断点续传共用同一记账，闸门不会漏计。"""
    paths = downloader.plan_rel_paths(
        [{"path": "data/data.yaml"}], []
    )
    session = _Session([_Response(content=b"names: [swimmer]")])
    first = downloader.fetch(paths, tmp_path, "http://proxy.invalid", session)
    assert first == {"written": 1, "resumed": 0, "failed": []}
    downloader.assert_download_complete(first, len(paths), shard="shard_000")
    second = downloader.fetch(paths, tmp_path, "http://proxy.invalid", _Session([]))
    assert second == {"written": 0, "resumed": 1, "failed": []}
    downloader.assert_download_complete(second, len(paths), shard="shard_000")


def test_limit_chunk_is_numerically_contiguous_not_lexicographically_banded():
    """锁住 chunk 语义：`--limit` 切的是帧号上最小的一段连续区间。

    字典序切出来是 1,10,100,1000,10000… 这种带状有洞的集合，chunk 边界没有帧号含义，
    也没法按「再来一段」扩量。注意：实测这并非 16 帧满窗稀少的根因（两种切法各 7 个
    满窗），真正的瓶颈是长 run 里的跟踪连续性——本测试只锁排序契约。
    """
    pairs = plan_file_pairs(_tree(range(1, 11001)), shard="shard_000")
    banded = [int(Path(path).stem) for path, _ in pairs[:400]]
    assert banded[:5] == [1, 10, 100, 1000, 10000]
    assert len(split_frame_runs(banded, max_gap=2)) > 1

    chunk = [
        int(Path(path).stem)
        for path, _ in downloader.order_pairs_numerically(pairs)[:400]
    ]
    assert chunk == list(range(1, 401))
    assert split_frame_runs(chunk, max_gap=2) == [list(range(1, 401))]


def test_numeric_ordering_keeps_the_class_table_first_under_a_pair_limit():
    """新排序不能挤掉 Ruling-7 的顺序保证：切完 limit，data/data.yaml 仍在最前。"""
    tree = _tree([2, 10, 1]) + [{"path": "data/data.yaml"}]
    pairs = downloader.order_pairs_numerically(plan_file_pairs(tree, shard="shard_000"))
    assert downloader.plan_rel_paths(tree, pairs[:1]) == [
        "data/data.yaml",
        "data/images/train/shard_000/1.jpg",
        "data/labels/train/shard_000/1.txt",
    ]


def test_non_numeric_stems_are_kept_and_sorted_last():
    """帧号非纯数字时不丢、也不插进连续区间中间把 run 打断。"""
    stems = ["12", "3", "preview"]
    tree = [
        {"path": f"data/images/train/shard_000/{stem}.jpg"} for stem in stems
    ] + [
        {"path": f"data/labels/train/shard_000/{stem}.txt"} for stem in stems
    ]
    ordered = downloader.order_pairs_numerically(plan_file_pairs(tree, shard="shard_000"))
    assert [path for path, _ in ordered] == [
        "data/images/train/shard_000/3.jpg",
        "data/images/train/shard_000/12.jpg",
        "data/images/train/shard_000/preview.jpg",
    ]
