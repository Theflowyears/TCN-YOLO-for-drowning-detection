"""Tests for Round 5 historical R01 candidate review UI, tensors, and track-decision expansion."""
from pathlib import Path
import json
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.historical_holdouts import identity, protection
from scripts.train_video_clip_head import load_blocked_groups
from scripts.v3_build_supervised_dataset import load_decision_map

SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
R5 = SUP / "round5"
REV = SUP / "review_r5"
PT_DIR = ROOT / "outputs/experiments/dual_v3/pretraining/r5_historical"
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"


def test_round5_review_ui_and_zero_leakage():
    assert (R5 / "summary.json").is_file()
    assert (R5 / "historical_windows.jsonl").is_file()
    assert (R5 / "track_to_windows.json").is_file()
    assert (REV / "index.html").is_file()

    summary = json.loads((R5 / "summary.json").read_text(encoding="utf-8"))
    assert summary["holdout_overlap"] == 0
    assert summary["strips_rendered"] > 0
    strips = list((REV / "strips").glob("*.jpg"))
    assert len(strips) == summary["strips_rendered"]

    prot = protection(ROOT / "outputs/joint", [])["blocked"]
    blk_g = set(load_blocked_groups()) | set(prot["group"])
    diag = {
        json.loads(l)["video_sha256"].lower()
        for l in (CAT / "val_video_diagnostic.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l).get("video_sha256")
    }
    blk_h = {h.lower() for h in prot["hash"]} | diag

    rows = [json.loads(l) for l in (R5 / "historical_windows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == summary["mapped_windows_total"]
    for r in rows:
        assert r["blind"] is False
        assert r["tier"] == "B_r5_historical_candidate"
        assert identity(r["canonical_group"]) not in blk_g
        assert r["sha256"].lower() not in blk_h

    for pt_p in PT_DIR.glob("*.pt"):
        td = torch.load(pt_p, map_location="cpu", weights_only=False)
        for w in td["windows"]:
            assert tuple(w["x"].shape) == (16, 32)
            assert torch.isfinite(w["x"]).all()


def test_round5_track_decision_expansion(tmp_path: Path):
    t2w = json.loads((R5 / "track_to_windows.json").read_text(encoding="utf-8"))
    sample_tk, wids = next((k, v) for k, v in t2w.items() if v)
    dec_p = tmp_path / "decisions_r5.json"
    dec_p.write_text(json.dumps({"decisions": {sample_tk: "distress_pos"}}), encoding="utf-8")
    expanded = load_decision_map([dec_p])
    for wid in wids:
        assert expanded[wid] == "distress_pos"
