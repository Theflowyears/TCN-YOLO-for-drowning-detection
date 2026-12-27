"""Tests for the dual-branch supervised_v4 cohort, screening UI, and aligned datasets."""
from pathlib import Path
import json
import sys
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.historical_holdouts import identity
from scripts.train_video_clip_head import load_blocked_groups

OUT = ROOT / "outputs/experiments/dual_v3/supervised_v4"
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"


def _diag_shas() -> set[str]:
    return {
        json.loads(line)["video_sha256"]
        for line in (CAT / "val_video_diagnostic.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("video_sha256")
    }


@pytest.mark.skipif(not (OUT / "cohort.json").is_file(), reason="requires local private dataset artifacts (not redistributed)")
def test_cohort_and_review_ui_exist():
    cohort = json.loads((OUT / "cohort.json").read_text(encoding="utf-8"))
    assert 35 <= cohort["total_videos"] <= 45
    assert cohort["blocked_overlap"] == 0
    assert cohort["regression_overlap"] == 0
    assert (OUT / "screening_summary.json").is_file()
    assert (OUT / "review/index.html").is_file()
    strips = list((OUT / "review/strips").glob("*.jpg"))
    assert len(strips) > 0


@pytest.mark.skipif(not (OUT / "dataset_summary.json").is_file(), reason="requires local private dataset artifacts (not redistributed)")
def test_dual_branch_datasets_aligned_and_leak_free():
    assert (OUT / "dataset_summary.json").is_file()
    tcn = torch.load(OUT / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem = torch.load(OUT / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)

    n = len(tcn["y"])
    assert n > 0
    assert tuple(tcn["x"].shape) == (n, 16, 32)
    assert tuple(tcn["mask"].shape) == (n, 16)
    assert tuple(tcn["frames"].shape) == (n, 16)
    assert tuple(sem["X"].shape) == (n, 2048)
    assert tuple(sem["X_sw22"].shape) == (n, 768)
    assert tuple(sem["X_sw16"].shape) == (n, 768)
    assert tuple(sem["X_r222"].shape) == (n, 512)

    assert torch.isfinite(tcn["x"]).all()
    assert torch.isfinite(sem["X"]).all()

    # Exact 1:1 alignment
    assert tcn["window_ids"] == sem["window_ids"]
    assert tcn["source_shas"] == sem["source_shas"]
    assert tcn["groups"] == sem["groups"]
    assert tcn["views"] == sem["views"]
    assert torch.equal(tcn["y"], sem["y"])

    # Both classes and multiple independent groups present
    uniq_y = set(tcn["y"].tolist())
    assert uniq_y == {0, 1}
    assert len(set(tcn["groups"])) >= 5

    # Zero leakage
    blocked = load_blocked_groups()
    diag = _diag_shas()
    assert all(identity(g) not in blocked for g in tcn["groups"])
    assert set(tcn["source_shas"]).isdisjoint(diag)
    assert tcn["blind"] is False and sem["blind"] is False


@pytest.mark.skipif(not (OUT / "decisions_r1.json").is_file(), reason="requires local private dataset artifacts (not redistributed)")
def test_decisions_r1_to_r5_and_round2_mining_integrity():
    assert (OUT / "decisions_r1.json").is_file()
    assert (OUT / "decisions_r2.json").is_file()
    assert (OUT / "decisions_r3.json").is_file()
    assert (OUT / "decisions_r4.json").is_file()
    assert (OUT / "decisions_r5.json").is_file()
    assert (OUT / "round6_user/decisions_r6_human.json").is_file()
    assert (OUT / "round7_user/decisions_r7_human.json").is_file()
    assert (OUT / "round8_user/decisions_r8_human.json").is_file()
    assert not (OUT / "decisions_r6_auto_audited.json").exists()
    tcn = torch.load(OUT / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    assert sum(1 for t, l in zip(tcn["tiers"], tcn["y"].tolist()) if t == "A" and l == 1) == 1115
    assert sum(1 for t, l in zip(tcn["tiers"], tcn["y"].tolist()) if t == "A" and l == 0) == 738
    assert not any(
        t in ("B_candidate", "B_mined", "B_civilian_candidate", "B_r4_candidate", "B_r5_historical_candidate", "B_r6_user_candidate")
        for t in tcn["tiers"]
    )

    r2_sum_p = OUT / "round2/mining_summary.json"
    assert r2_sum_p.is_file()
    r2_sum = json.loads(r2_sum_p.read_text(encoding="utf-8"))
    assert r2_sum["blocked_overlap"] == 0
    assert r2_sum["regression_overlap"] == 0
    assert (OUT / "review_r2/index.html").is_file()

    blocked = load_blocked_groups()
    diag = _diag_shas()
    mined_lines = [json.loads(l) for l in (OUT / "round2/mined_windows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(mined_lines) > 0
    assert all(identity(r["canonical_group"]) not in blocked for r in mined_lines)
    assert all(r["sha256"] not in diag for r in mined_lines)
    assert all(r["blind"] is False for r in mined_lines)


def test_round3_civilian_drowning_windows_and_ui():
    r3_sum_p = OUT / "round3/summary.json"
    if not r3_sum_p.is_file():
        return
    r3_sum = json.loads(r3_sum_p.read_text(encoding="utf-8"))
    assert r3_sum["holdout_overlap"] == 0
    assert r3_sum["total_passed"] > 0
    assert (OUT / "review_r3/index.html").is_file()
    assert len(list((OUT / "review_r3/strips").glob("*.jpg"))) == r3_sum["strips_rendered"]

    blocked = load_blocked_groups()
    diag = _diag_shas()
    rows = [json.loads(l) for l in (OUT / "round3/civilian_windows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) > 0
    assert all(identity(r["canonical_group"]) not in blocked for r in rows)
    assert all(r["sha256"] not in diag for r in rows)
    assert all(r["blind"] is False for r in rows)


