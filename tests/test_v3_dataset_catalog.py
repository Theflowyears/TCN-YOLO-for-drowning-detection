"""Tests for the complete unified dataset catalog across both repositories."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_catalog_summary_and_hashes():
    summary_p = CAT / "catalog_summary.json"
    assert summary_p.is_file()
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["training_authorized"] is False
    assert summary["blind_test_unsealing_authorized"] is False
    integrity = summary["integrity"]
    assert integrity["yolo_holdout_exact_overlap"] == 0
    assert integrity["yolo_internal_duplicates"] == 0
    assert integrity["ssl_internal_duplicates"] == 0
    assert integrity["ssl_overlap_with_supervised"] == 0
    assert integrity["tier_a_leakage"] is False

    for fname, expected_sha in summary["manifests_sha256"].items():
        p = CAT / fname
        assert p.is_file(), f"Missing manifest {fname}"
        assert _sha256(p) == expected_sha, f"SHA-256 mismatch for {fname}"


def test_train_yolo_master_clean_and_disjoint_from_val():
    val_rows = _read_jsonl(CAT / "val_yolo_frozen.jsonl")
    train_rows = _read_jsonl(CAT / "train_yolo_master.jsonl")
    assert len(val_rows) > 0 and len(train_rows) > 0
    assert all(r["allow_training"] is False and r["blind"] is False for r in val_rows)

    val_shas = {r["sha256"] for r in val_rows}
    train_shas = [r["sha256"] for r in train_rows]
    assert len(train_shas) == len(set(train_shas))
    assert val_shas.isdisjoint(set(train_shas))
    assert all(r["tier"] == "D" and r["blind"] is False for r in train_rows)


def test_train_tcn_ssl_master_clean():
    ssl_rows = _read_jsonl(CAT / "train_tcn_ssl_master.jsonl")
    sup_rows = _read_jsonl(CAT / "train_tcn_supervised_master.jsonl")
    assert len(ssl_rows) > 0
    keys = [(r["source_sha256"], r["frame_index"]) for r in ssl_rows]
    assert len(keys) == len(set(keys))
    assert all(r["tier"] == "C" and r["blind"] is False for r in ssl_rows)
    assert all("swimxyz" not in r["source_group"].lower() for r in ssl_rows)
    assert all("swimxyz" not in r["pool"].lower() for r in ssl_rows)

    sup_keys = {
        (r["source_sha256"], int(f))
        for r in sup_rows
        if r.get("source_sha256")
        for f in r.get("frames", [])
    }
    assert sup_keys.isdisjoint(set(keys))


def test_train_video_raw_inventory_clean():
    diag_rows = _read_jsonl(CAT / "val_video_diagnostic.jsonl")
    vid_rows = _read_jsonl(CAT / "train_video_raw_inventory.jsonl")
    assert len(vid_rows) > 0
    diag_shas = {r["video_sha256"] for r in diag_rows if r.get("video_sha256")}
    vid_shas = [r["sha256"] for r in vid_rows]
    assert len(vid_shas) == len(set(vid_shas))
    assert diag_shas.isdisjoint(set(vid_shas))
    assert all("swimxyz" not in r["pool"].lower() and "swimxyz" not in r["name"].lower() for r in vid_rows)
    assert all(r["blind"] is False for r in vid_rows)


def test_preprocessed_unpacked_yolo_labels_valid():
    unpacked = ROOT / "outputs/experiments/dual_v3/preprocessed/yolo_unpacked/manifest.jsonl"
    assert unpacked.is_file()
    rows = _read_jsonl(unpacked)
    assert len(rows) > 0
    for r in rows[:250] + rows[-250:]:
        lp = Path(r["label_path"])
        assert lp.is_file(), f"Missing label {lp}"
        lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == r["box_count"]
        for ln in lines:
            parts = ln.split()
            assert len(parts) == 5 and parts[0] == "0"
            cx, cy, w, h = map(float, parts[1:])
            assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
            assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0

