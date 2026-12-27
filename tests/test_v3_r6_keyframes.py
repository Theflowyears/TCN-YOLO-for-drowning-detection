"""Unit tests for R6 sparse keyframe annotator HTML and downstream builder."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from v3_build_r6_from_keyframes import (
    build_windows_from_dense_track,
    export_yolo_patch,
    interpolate_track_boxes,
)


def test_interpolate_track_boxes_linear_and_clamped():
    kfs = [
        {"t": 2.0, "box": [0.4, 0.4, 0.6, 0.6]},
        {"t": 0.0, "box": [-0.1, 0.0, 0.1, 0.2]},
    ]
    dense = interpolate_track_boxes(kfs, fps=30.0, step=3)
    assert len(dense) == 21
    assert dense[0][0] == 0 and dense[-1][0] == 60
    assert all(b[0] > a[0] for a, b in zip(dense, dense[1:]))
    # Clamped endpoint at t=0
    assert dense[0][2] == [0.0, 0.0, 0.1, 0.2]
    # Exact endpoint at t=2.0
    assert np.allclose(dense[-1][2], [0.4, 0.4, 0.6, 0.6])
    # Midpoint at t=1.0 (index 10)
    assert np.allclose(dense[10][2], [0.2, 0.2, 0.35, 0.4])


def test_build_windows_from_dense_track_synthetic(tmp_path: Path):
    vid = tmp_path / "synth.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
    for i in range(90):
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        cx = 40 + i
        cv2.circle(img, (cx % 150, 60), 14, (200, 180, 150), -1)
        writer.write(img)
    writer.release()

    kfs = [
        {"t": 0.0, "box": [0.15, 0.35, 0.35, 0.65]},
        {"t": 2.4, "box": [0.65, 0.35, 0.85, 0.65]},
    ]
    dense = interpolate_track_boxes(kfs, fps=30.0, step=3, max_frame=89)
    assert len(dense) == 25
    wins = build_windows_from_dense_track(vid, dense, track_num=1, stride=8)
    # 25 points with window=16, stride=8 -> starts at 0 and 8
    assert len(wins) == 2
    for w in wins:
        assert len(w["frames"]) == 16
        assert tuple(w["x"].shape) == (16, 32)
        assert torch.isfinite(w["x"]).all()
        assert w["view"] == "surface"


def test_export_yolo_patch_merges_concurrent_tracks(tmp_path: Path):
    frame = np.full((100, 200, 3), 120, dtype=np.uint8)
    decoded = {0: frame, 15: frame, 30: frame}
    tracks_dense = {
        "T1": {0: [0.1, 0.2, 0.3, 0.4], 15: [0.15, 0.2, 0.35, 0.4], 30: [0.2, 0.2, 0.4, 0.4]},
        "T2": {15: [0.5, 0.5, 0.7, 0.9]},
    }
    stats = export_yolo_patch(decoded, tracks_dense, keyframe_frames={15}, out_dir=tmp_path, stem="ud_test", fps=30.0, sample_interval_s=0.5)
    assert stats["images"] == 3
    assert stats["boxes"] == 4
    lbl15 = (tmp_path / "labels/ud_test_f000015.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(lbl15) == 2
    for ln in lbl15:
        parts = ln.split()
        assert parts[0] == "0" and len(parts) == 5


def test_annotator_html_has_all_13_valid_videos():
    html_p = ROOT / "outputs/experiments/dual_v3/supervised_v4/annotate_r6_user/index.html"
    assert html_p.is_file()
    html = html_p.read_text(encoding="utf-8")
    m = re.search(r"const VIDEOS = (\[.*?\]);\nconst STORE_KEY", html, re.S)
    assert m is not None
    videos = json.loads(m.group(1))
    assert len(videos) == 13
    stems = [v["stem"] for v in videos]
    assert stems == [f"ud_{i:02d}" for i in range(1, 14)]
    for v in videos:
        resolved = (html_p.parent / v["src"]).resolve()
        assert resolved.is_file(), f"Missing video: {resolved}"
