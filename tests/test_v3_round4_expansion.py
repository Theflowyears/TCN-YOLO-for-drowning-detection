"""Tests for Round 4 academic-request drop, public acquisition, normal-swimming manifold, and R4 review UI."""
from pathlib import Path
import json
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.historical_holdouts import identity, protection
from scripts.train_video_clip_head import load_blocked_groups

REG = ROOT / "outputs/experiments/dual_v3/registry"
ACQ_R4 = ROOT / "outputs/experiments/dual_v3/acquisition/round4_public"
SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
R4 = SUP / "round4"
CAT = REG / "dataset_catalog"


def _protected():
    prot = protection(ROOT / "outputs/joint", [])["blocked"]
    blk_g = set(load_blocked_groups()) | set(prot["group"])
    blk_v = set(prot["video"])
    diag = {
        json.loads(l)["video_sha256"].lower()
        for l in (CAT / "val_video_diagnostic.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l).get("video_sha256")
    }
    blk_h = {h.lower() for h in prot["hash"]} | diag
    return blk_g, blk_v, blk_h


def test_academic_requests_dropped():
    p = REG / "academic_requests_dropped_20261224.json"
    assert p.is_file()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["academic_requests_active"] is False
    assert data["reason"] == "user_dropped_20261224"
    assert len(data["dropped_requests"]) == 4
    src_md = (ROOT / "docs/v3-sources.md").read_text(encoding="utf-8")
    assert "已放弃" in src_md and "academic_requests_dropped_20261224.json" in src_md


def test_round4_public_acquisition_manifest():
    assert (ACQ_R4 / "manifest.json").is_file()
    assert (ACQ_R4 / "report.json").is_file()
    report = json.loads((ACQ_R4 / "report.json").read_text(encoding="utf-8"))
    assert report["holdout_overlap"] == 0
    manifest = json.loads((ACQ_R4 / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == report["total_videos"]
    blk_g, blk_v, blk_h = _protected()
    for row in manifest:
        assert row["blind"] is False
        assert identity(row["source_group"]) not in blk_g
        assert Path(row["path"]).stem.casefold() not in blk_v
        assert row["sha256"].lower() not in blk_h


def test_normal_swimming_manifold_clean_and_valid():
    pt_p = R4 / "normal_manifold_windows.pt"
    sum_p = R4 / "normal_manifold_summary.json"
    assert pt_p.is_file() and sum_p.is_file()
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    assert summary["blocked_overlap"] == 0
    assert summary["regression_overlap"] == 0
    assert summary["underwater_malta_count"] == 0
    assert summary["distress_pos_overlap"] == 0

    payload = torch.load(pt_p, map_location="cpu", weights_only=False)
    n = len(payload["window_ids"])
    assert n == summary["total_windows"] and n > 0
    assert tuple(payload["x"].shape) == (n, 16, 32)
    assert torch.isfinite(payload["x"]).all()
    assert payload["blind"] is False

    blk_g, _, blk_h = _protected()
    assert all(identity(g) not in blk_g for g in payload["groups"])
    assert set(s.lower() for s in payload["source_shas"]).isdisjoint(blk_h)
    for t in payload["titles"]:
        assert "UNDER" not in t.upper() and "UNDERWATER" not in t.upper()

    # Zero overlap with confirmed distress_pos window IDs
    sup_tcn = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    pos_wids = {wid for wid, l in zip(sup_tcn["window_ids"], sup_tcn["y"].tolist()) if l == 1}
    assert set(payload["window_ids"]).isdisjoint(pos_wids)


def test_round4_mined_candidates_and_review_ui():
    sum_p = R4 / "summary.json"
    cands_p = R4 / "mined_candidates.jsonl"
    html_p = SUP / "review_r4/index.html"
    assert sum_p.is_file() and cands_p.is_file() and html_p.is_file()
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    assert summary["holdout_overlap"] == 0
    strips = list((SUP / "review_r4/strips").glob("*.jpg"))
    assert len(strips) == summary["strips_rendered"]

    blk_g, _, blk_h = _protected()
    rows = [json.loads(l) for l in cands_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == summary["total_mined_passed"]
    for r in rows:
        assert r["blind"] is False
        assert r["tier"] == "B_r4_candidate"
        assert identity(r["canonical_group"]) not in blk_g
        assert r["sha256"].lower() not in blk_h
