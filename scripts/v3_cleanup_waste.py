"""Safely remove confirmed disk waste and write an auditable cleanup log.

Removes only:
  1. Irrelevant Kaggle dataset: acquisition/kaggle/bhushankumarkashyap_drowning
  2. Leftover .part download fragments (verifying v1.zip exists for Kaggle parts)
  3. Synthetic swimxyz video directories (data/external/swimxyz_aerial*)
  4. Exact SHA-256 duplicate real video copies (verifying primary copy still exists)

Does NOT touch validation/regression sets, historical weights, or dual_v3/bundle/*.zip.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "outputs/experiments/dual_v3"
CAT = V3 / "registry/dataset_catalog"
VID_EXTS = {".mp4", ".mov", ".webm", ".ogv", ".mkv", ".avi"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    free_before_bytes = shutil.disk_usage(ROOT).free
    deleted: list[dict] = []
    skipped: list[dict] = []

    def _rm_file(p: Path, reason: str, extra: dict | None = None) -> None:
        if not p.is_file():
            skipped.append({"path": str(p), "reason": "not_found"})
            return
        sz = p.stat().st_size
        p.unlink()
        rec = {"path": str(p.relative_to(ROOT)), "bytes": sz, "reason": reason}
        if extra:
            rec.update(extra)
        deleted.append(rec)

    def _rm_dir(d: Path, reason: str) -> None:
        if not d.is_dir():
            skipped.append({"path": str(d), "reason": "dir_not_found"})
            return
        files = [p for p in d.rglob("*") if p.is_file()]
        sz = sum(p.stat().st_size for p in files)
        shutil.rmtree(d)
        deleted.append({
            "path": str(d.relative_to(ROOT)),
            "bytes": sz,
            "file_count": len(files),
            "reason": reason,
        })

    # 1. Irrelevant Kaggle dataset (Active/Sleep/Yawn)
    _rm_dir(V3 / "acquisition/kaggle/bhushankumarkashyap_drowning", "irrelevant_kaggle_dataset")

    # 2. Leftover .part fragments
    part_targets = [
        (V3 / "acquisition/rescue_surf/721246.part", None),
        (V3 / "acquisition/rescue_surf/741559.part", None),
        (
            V3 / "acquisition/kaggle/nikolasgegenava_sard-search-and-rescue/v1.part",
            V3 / "acquisition/kaggle/nikolasgegenava_sard-search-and-rescue/v1.zip",
        ),
        (
            V3 / "acquisition/kaggle/nvbangg_yolo-drowning-dataset/v1.part",
            V3 / "acquisition/kaggle/nvbangg_yolo-drowning-dataset/v1.zip",
        ),
    ]
    for part_p, required_zip in part_targets:
        if required_zip is not None and not required_zip.is_file():
            skipped.append({"path": str(part_p.relative_to(ROOT)), "reason": "missing_completed_zip"})
            continue
        _rm_file(part_p, "leftover_download_part")

    # 3. Synthetic swimxyz directories
    for sd in (ROOT / "data/external/swimxyz_aerial", ROOT / "data/external/swimxyz_aerial_expanded"):
        _rm_dir(sd, "synthetic_swimxyz")

    # 4. Exact SHA-256 duplicate real video copies
    vid_rows = read_jsonl(CAT / "train_video_raw_inventory.jsonl")
    diag_rows = read_jsonl(CAT / "val_video_diagnostic.jsonl")
    diag_shas = {r["video_sha256"] for r in diag_rows if r.get("video_sha256")}
    primary_by_sha = {r["sha256"]: Path(r["path"]).resolve() for r in vid_rows}
    kept_paths = set(primary_by_sha.values())

    for base in (ROOT / "data/external", V3 / "acquisition"):
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not (p.is_file() and p.suffix.lower() in VID_EXTS):
                continue
            rp = p.resolve()
            if rp in kept_paths:
                continue
            h = sha256_file(p)
            if h in diag_shas:
                skipped.append({"path": str(p.relative_to(ROOT)), "reason": "protected_diagnostic_regression"})
                continue
            primary = primary_by_sha.get(h)
            if primary is None or not primary.is_file() or primary == rp:
                skipped.append({"path": str(p.relative_to(ROOT)), "reason": "no_verified_primary_copy"})
                continue
            _rm_file(
                p,
                "exact_duplicate_video",
                {"sha256": h, "kept_primary": str(primary.relative_to(ROOT))},
            )

    free_after_bytes = shutil.disk_usage(ROOT).free
    total_bytes = sum(r["bytes"] for r in deleted)

    # Verify all primary video paths in train_video_raw_inventory.jsonl still exist
    missing_primary = [r["path"] for r in vid_rows if not Path(r["path"]).is_file()]

    log = {
        "schema_version": "1.0",
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "total_deleted_items": len(deleted),
        "total_deleted_bytes": total_bytes,
        "total_deleted_gb": round(total_bytes / 1e9, 3),
        "free_before_gib": round(free_before_bytes / (1024 ** 3), 2),
        "free_after_gib": round(free_after_bytes / (1024 ** 3), 2),
        "freed_gib": round((free_after_bytes - free_before_bytes) / (1024 ** 3), 2),
        "missing_primary_videos_after_cleanup": len(missing_primary),
        "deleted": deleted,
        "skipped": skipped,
    }
    log_path = CAT / "cleanup_log_20261224.json"
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "deleted_items": len(deleted),
        "deleted_gb": log["total_deleted_gb"],
        "free_before_gib": log["free_before_gib"],
        "free_after_gib": log["free_after_gib"],
        "missing_primary_videos": len(missing_primary),
        "skipped_count": len(skipped),
    }, ensure_ascii=False, indent=2))
    if missing_primary:
        raise RuntimeError(f"Primary videos missing after cleanup: {missing_primary[:5]}")


if __name__ == "__main__":
    main()
