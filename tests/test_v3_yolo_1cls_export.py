"""Tests for the Ultralytics-ready 1-class (`0: person`) YOLO export."""
from pathlib import Path
import json
import yaml

ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"
OUT = ROOT / "outputs/experiments/dual_v3/preprocessed/yolo_ready_1cls"


def test_yamls_and_summary_valid():
    summary_p = OUT / "build_summary.json"
    assert summary_p.is_file()
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["nc"] == 1
    assert summary["names"] == {"0": "person"}
    for k, v in summary["leakage_checks"].items():
        assert v == 0, f"Leakage check failed for {k}: {v}"
    for yname in summary["yamls"]:
        yp = OUT / yname
        assert yp.is_file(), f"Missing {yname}"
        cfg = yaml.safe_load(yp.read_text(encoding="utf-8"))
        assert cfg["nc"] == 1
        assert cfg["names"][0] == "person"
        assert cfg["train"] == "images/train"


def test_image_label_counts_and_strict_1cls_format():
    summary = json.loads((OUT / "build_summary.json").read_text(encoding="utf-8"))
    for split, info in summary["splits"].items():
        img_dir = OUT / "images" / split
        lbl_dir = OUT / "labels" / split
        imgs = [p for p in img_dir.iterdir() if p.is_file()]
        lbls = [p for p in lbl_dir.iterdir() if p.suffix == ".txt"]
        assert len(imgs) == info["exported_images"]
        assert len(lbls) == info["exported_images"]
        assert len(imgs) == len(lbls)
        sample = sorted(lbls)[:150] + sorted(lbls)[-150:]
        for lp in sample:
            for line in lp.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if not parts:
                    continue
                assert len(parts) == 5 and parts[0] == "0", f"Bad label in {lp}: {line}"
                cx, cy, w, h = map(float, parts[1:])
                assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
                assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0


def test_train_val_zero_overlap_against_frozen_holdouts():
    holdout_shas = {
        json.loads(ln)["sha256"][:12]
        for ln in (CAT / "val_yolo_frozen.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    train_prefixes = {
        p.stem.split("_", 1)[1]
        for p in (OUT / "images/train").iterdir()
        if p.is_file()
    }
    assert train_prefixes.isdisjoint(holdout_shas)
