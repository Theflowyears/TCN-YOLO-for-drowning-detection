"""Tests for 2026-12-24 authorization notice and consolidated Tier A/B/C/D manifests."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "outputs/experiments/dual_v3/registry"
OUT = REG / "consolidated"
AUTH = REG / "authorization_notice_20261224.json"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_authorization_notice_valid():
    assert AUTH.is_file()
    data = json.loads(AUTH.read_text(encoding="utf-8"))
    assert data["local_processing_authorized"] is True
    assert data["blind_test_unsealing_authorized"] is False
    assert data["training_authorized"] is False
    idra = data["idra_lgpl_confirmation"]
    assert "LGPL v3.0" in idra["license"]
    assert idra["from"].endswith("<research@idra.world>")


def test_master_summary_integrity():
    master_path = OUT / "master_summary.json"
    assert master_path.is_file()
    master = json.loads(master_path.read_text(encoding="utf-8"))
    assert master["training_authorized"] is False
    assert master["blind_test_unsealing_authorized"] is False
    integrity = master["integrity"]
    assert integrity["yolo_holdout_exact_overlap"] == 0
    assert integrity["yolo_internal_duplicates"] == 0
    assert integrity["ssl_internal_duplicates"] == 0
    assert integrity["ssl_overlap_with_tier_ab"] == 0


def test_yolo_tier_d_dedup_and_holdout():
    rows = _read_jsonl(OUT / "yolo_tier_d.jsonl")
    assert len(rows) > 0
    shas = [r["sha256"] for r in rows]
    assert len(shas) == len(set(shas))
    assert all(r["tier"] == "D" and r["blind"] is False for r in rows)
    yolo_sum = json.loads((OUT / "yolo_summary.json").read_text(encoding="utf-8"))
    assert yolo_sum["holdout_exact_overlap_in_tier_d"] == 0
    assert yolo_sum["internal_sha256_duplicates_in_tier_d"] == 0
    assert yolo_sum["stats"]["legacy_excluded_exact_holdout"] >= 588


def test_tcn_ssl_tier_c_clean():
    ssl_rows = _read_jsonl(OUT / "tcn_ssl_tier_c.jsonl")
    assert len(ssl_rows) > 0
    keys = [(r["source_sha256"], r["frame_index"]) for r in ssl_rows]
    assert len(keys) == len(set(keys))
    assert all(r["tier"] == "C" and r["blind"] is False for r in ssl_rows)
    assert all("swimxyz" not in r["source_group"].lower() for r in ssl_rows)
    assert all("swimxyz" not in r["pool"].lower() for r in ssl_rows)

    sup_rows = _read_jsonl(OUT / "tcn_supervised_tier_ab.jsonl")
    sup_keys = {
        (r["source_sha256"], int(f))
        for r in sup_rows
        if r.get("source_sha256")
        for f in r.get("frames", [])
    }
    assert sup_keys.isdisjoint(set(keys))


def test_tier_b_never_mislabeled_as_tier_a_or_blind():
    sup_rows = _read_jsonl(OUT / "tcn_supervised_tier_ab.jsonl")
    assert len(sup_rows) > 0
    for r in sup_rows:
        assert r["blind"] is False
        if r.get("status") in {"weak_negative", "pool_annotation_interval", "diagnostic_only"}:
            assert r["tier"] == "B"
        if r.get("status") == "pending_role_resolution":
            assert r["tier"] == "quarantine"
    assert not any(r["tier"] == "A" for r in sup_rows)

    sem_rows = _read_jsonl(OUT / "semantic_tier_ab.jsonl")
    assert all(r["blind"] is False and r["tier"] != "A" for r in sem_rows)
