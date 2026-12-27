# tests/test_seadronessee_windows.py
"""SeaDronesSee 建窗：train-only 断言与写入路径约束（全合成，不依赖本机产物）。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_seadronessee_windows.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("bsw", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_built_windows_are_all_negative_and_train(seadronessee_mirror, tmp_path):
    seadronessee_mirror(tmp_path, list(range(1, 41)))
    payload, windows, summary = _load_script().build_source_windows(
        tmp_path, appearance=None
    )
    assert payload["labels"].tolist() == [0] * len(windows)
    assert {item.split for item in windows} == {"train"}
    assert summary["feature_dim"] == 8
    assert all(group.startswith("sd:") for group in payload["groups"])


def test_appearance_none_is_flagged_as_mechanics_only(seadronessee_mirror, tmp_path):
    seadronessee_mirror(tmp_path, list(range(1, 41)))
    with pytest.raises(ValueError, match="mobilenet"):
        _load_script().build_source_windows(
            tmp_path, appearance=None, require_appearance=True
        )


def test_empty_source_yields_clear_error(seadronessee_mirror, tmp_path):
    seadronessee_mirror(tmp_path, [])
    with pytest.raises(ValueError, match="no swimmer"):
        _load_script().build_source_windows(tmp_path, appearance=None)


def test_writing_outside_the_dedicated_dir_is_refused():
    with pytest.raises(ValueError, match="outside"):
        _load_script().resolve_out_dir("data/tcn")
