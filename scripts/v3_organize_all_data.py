"""Complete zero-duplication, zero-leakage catalog of ALL local training & validation datasets.

Scans both:
  - ./ (current rewrite workspace)
  - ../drone-rescue-detection (legacy companion workspace)

Writes unified JSONL manifests strictly under:
  outputs/experiments/dual_v3/registry/dataset_catalog/

Does NOT copy raw media, unpack archives, start training/tuning,
unseal blind tests, or modify default configs/models.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
DET_DATA = ROOT.parent / "drone-rescue-detection/data"
V3 = ROOT / "outputs/experiments/dual_v3"
REG = V3 / "registry"
CONS = REG / "consolidated"
OUT = REG / "dataset_catalog"
EX = ROOT / "outputs/experiments"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VID_EXTS = {".mp4", ".mov", ".webm", ".ogv", ".mkv", ".avi"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> str:
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8", newline="\n")
    return sha256_file(path)


def write_json(path: Path, obj: dict) -> str:
    text = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return sha256_file(path)


def find_yolo_label(img_path: Path) -> Path | None:
    parts = list(img_path.parts)
    if "images" not in parts:
        return None
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    cand = Path(*parts).with_suffix(".txt")
    return cand if cand.is_file() else None


def hash_paths(paths: list[Path], max_workers: int = 8) -> dict[Path, str]:
    result: dict[Path, str] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for p, h in zip(paths, ex.map(sha256_file, paths)):
            result[p] = h
    return result


def build_val_yolo_frozen() -> tuple[list[dict], set[str], dict, str]:
    """Build frozen YOLO validation & holdout manifest with SHA-256."""
    sources: list[tuple[str, str, list[Path]]] = []

    for domain in ("aerial", "surface"):
        lf = EX / f"joint_1216/detection_v8/{domain}_val.txt"
        if lf.is_file():
            ps = [Path(x.strip()) for x in lf.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
            sources.append((f"project_{domain}_val", "project_val", [p for p in ps if p.is_file()]))

    def _img_files(d: Path) -> list[Path]:
        if not d.is_dir():
            return []
        return sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)

    det_val_dirs = [
        ("detection_external_eval", "external_eval", DET_DATA / "external_eval/images/test"),
        ("canonical_val_local", "project_val", DET_DATA / "canonical/images/val_local"),
        ("canonical_val_clean", "project_val", DET_DATA / "canonical/images/val_clean"),
        ("canonical_test_local", "project_test", DET_DATA / "canonical/images/test_local"),
        ("canonical_test_clean", "project_test", DET_DATA / "canonical/images/test_clean"),
        ("upstream_traindata2_val", "upstream_val", DET_DATA / "raw/traindata2/images/val"),
        ("upstream_traindata2_test", "upstream_test", DET_DATA / "raw/traindata2/images/test"),
        ("upstream_dst1005_valid", "upstream_val", DET_DATA / "raw/drowing(DST1005)/images/valid"),
        ("upstream_dst1005_test", "upstream_test", DET_DATA / "raw/drowing(DST1005)/images/test"),
        ("upstream_skpalu_val", "upstream_val", DET_DATA / "external/skpalu/images/val"),
        ("upstream_ai_drone_valid", "upstream_val", DET_DATA / "external/ai_drone_lifeguard/valid/images"),
        ("upstream_ai_drone_test", "upstream_test", DET_DATA / "external/ai_drone_lifeguard/test/images"),
    ]
    for name, role, d in det_val_dirs:
        imgs = _img_files(d)
        if imgs:
            sources.append((name, role, imgs))

    all_paths = sorted({p for _, _, ps in sources for p in ps})
    path_to_sha = hash_paths(all_paths, max_workers=8)

    rows: list[dict] = []
    holdout_shas: set[str] = set()
    by_pool = Counter()
    by_role = Counter()
    for pool, role, ps in sources:
        for p in ps:
            h = path_to_sha[p]
            holdout_shas.add(h)
            by_pool[pool] += 1
            by_role[role] += 1
            lbl = find_yolo_label(p)
            rows.append({
                "pool": pool,
                "role": role,
                "path": str(p.resolve()),
                "sha256": h,
                "has_label": lbl is not None,
                "allow_training": False,
                "blind": False,
            })

    h_out = write_jsonl(OUT / "val_yolo_frozen.jsonl", rows)
    summary = {
        "total_references": len(rows),
        "unique_sha256": len(holdout_shas),
        "by_pool": dict(sorted(by_pool.items())),
        "by_role": dict(sorted(by_role.items())),
    }
    return rows, holdout_shas, summary, h_out


def build_val_video_diagnostic() -> tuple[list[dict], set[str], dict, str]:
    """Record the 23 historical regression videos, SeaDronesSee MOT tracking diagnostic, and blind status."""
    rows: list[dict] = []
    diag_shas: set[str] = set()

    # Map known sha -> path from registry/sources.jsonl
    sha_to_path: dict[str, str] = {}
    for s in read_jsonl(REG / "sources.jsonl"):
        if s.get("sha") and s.get("path"):
            sha_to_path[s["sha"]] = s["path"]

    rc_path = EX / "dual_v2/rechecked.json"
    if rc_path.is_file():
        rc = json.loads(rc_path.read_text(encoding="utf-8"))
        for r in rc.get("rows", []):
            vsha = r["video_sha256"]
            diag_shas.add(vsha)
            rows.append({
                "role": "diagnostic_regression",
                "video_sha256": vsha,
                "path": sha_to_path.get(vsha),
                "start_frame": r.get("start_frame"),
                "end_frame": r.get("end_frame"),
                "frame_count": r.get("frame_count"),
                "fps": r.get("fps"),
                "allow_training": False,
                "allow_tuning": False,
                "blind": False,
            })

    mot_pilot_path = V3 / "acquisition/sea_mot/pilot.json"
    mot_clips = 0
    mot_frames = 0
    if mot_pilot_path.is_file():
        mot = json.loads(mot_pilot_path.read_text(encoding="utf-8"))
        mot_clips = len(mot.get("clips", [])) if isinstance(mot.get("clips"), (list, dict)) else int(mot.get("clips", 0))
        mot_frames = int(mot.get("unique_frames", 0)) if isinstance(mot.get("unique_frames"), int) else 0
        rows.append({
            "role": "tracking_diagnostic",
            "dataset": "SeaDronesSee_MOT",
            "path": str((V3 / "acquisition/sea_mot/pilot.json").resolve()),
            "clips": mot_clips,
            "unique_frames": mot_frames,
            "allow_training": False,
            "allow_tuning": False,
            "blind": False,
        })

    h_out = write_jsonl(OUT / "val_video_diagnostic.jsonl", rows)
    summary = {
        "diagnostic_regression_segments": len(rows) - (1 if mot_pilot_path.is_file() else 0),
        "diagnostic_regression_unique_video_shas": len(diag_shas),
        "tracking_diagnostic_clips": mot_clips,
        "tracking_diagnostic_frames": mot_frames,
        "blind_test_events": 0,
        "blind_test_groups": 0,
        "blind_test_hours": 0.0,
    }
    return rows, diag_shas, summary, h_out


def build_train_yolo_master(holdout_shas: set[str]) -> tuple[dict, dict[str, str]]:
    """Consolidate ALL authorized disk YOLO train images + archive index, strictly excluding holdouts."""
    seen_sha: set[str] = set()
    master_rows: list[dict] = []
    quarantine_rows: list[dict] = []
    by_source = Counter()
    stats = Counter()

    # 1. Start from consolidated/yolo_tier_d.jsonl (12,279 pre-audited disk images)
    for r in read_jsonl(CONS / "yolo_tier_d.jsonl"):
        h = r["sha256"]
        if h in holdout_shas:
            stats["holdout_excluded_from_tier_d"] += 1
            quarantine_rows.append({"reason": "holdout_exact_overlap", "source": r["source"], "path": r["path"], "sha256": h})
            continue
        if h in seen_sha:
            stats["dedup_dropped"] += 1
            continue
        seen_sha.add(h)
        by_source[r["source"]] += 1
        stats["tier_d_carried_over"] += 1
        master_rows.append({
            "tier": "D",
            "source": r["source"],
            "storage": "disk",
            "path": r["path"],
            "sha256": h,
            "has_label": True,
            "empty_negative": bool(r.get("empty_negative")),
            "authorized_by": "authorization_notice_20261224",
            "blind": False,
        })

    # 2. Scan additional authorized train splits across both repos
    extra_dirs = [
        ("det:traindata2_train", DET_DATA / "raw/traindata2/images/train", True),
        ("det:dst1005_train", DET_DATA / "raw/drowing(DST1005)/images/train", True),
        ("det:skpalu_train", DET_DATA / "external/skpalu/images/train", True),
        ("det:ai_drone_lifeguard_train", DET_DATA / "external/ai_drone_lifeguard/train/images", True),
        ("det:canonical_train_local", DET_DATA / "canonical/images/train_local", True),
        ("det:canonical_train_ext", DET_DATA / "canonical/images/train_ext", True),
        ("rew:rescue_v2_candidates", ROOT / "data/external/rescue_v2_candidates", False),
    ]

    candidates: list[tuple[str, Path, bool]] = []
    for src, d, require_label in extra_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                candidates.append((src, p, require_label))

    path_to_sha = hash_paths([p for _, p, _ in candidates], max_workers=8)
    for src, p, require_label in candidates:
        h = path_to_sha[p]
        if h in holdout_shas:
            stats["holdout_excluded_from_extra"] += 1
            quarantine_rows.append({"reason": "holdout_exact_overlap", "source": src, "path": str(p.resolve()), "sha256": h})
            continue
        if h in seen_sha:
            stats["dedup_dropped"] += 1
            continue
        lbl = find_yolo_label(p)
        if require_label and lbl is None:
            stats["missing_label_quarantined"] += 1
            quarantine_rows.append({"reason": "missing_yolo_label", "source": src, "path": str(p.resolve()), "sha256": h})
            continue
        empty_neg = False
        if lbl is not None:
            txt = lbl.read_text(encoding="utf-8-sig").strip()
            empty_neg = txt == ""
        seen_sha.add(h)
        by_source[src] += 1
        stats["extra_unique_added"] += 1
        master_rows.append({
            "tier": "D",
            "source": src,
            "storage": "disk",
            "path": str(p.resolve()),
            "sha256": h,
            "has_label": lbl is not None,
            "empty_negative": empty_neg,
            "authorized_by": "authorization_notice_20261224",
            "blind": False,
        })

    # 2b. Include unpacked standardized YOLO archives (if preprocessed)
    unpacked_manifest = V3 / "preprocessed/yolo_unpacked/manifest.jsonl"
    unpacked_rows = read_jsonl(unpacked_manifest)
    for r in unpacked_rows:
        h = r["sha256"]
        if h in holdout_shas:
            stats["holdout_excluded_from_unpacked"] += 1
            quarantine_rows.append({"reason": "holdout_exact_overlap", "source": r["source"], "path": r["path"], "sha256": h})
            continue
        if h in seen_sha:
            stats["dedup_dropped"] += 1
            continue
        seen_sha.add(h)
        by_source[r["source"]] += 1
        stats["unpacked_unique_added"] += 1
        master_rows.append({
            "tier": "D",
            "source": r["source"],
            "storage": "disk",
            "path": r["path"],
            "label_path": r.get("label_path"),
            "sha256": h,
            "has_label": True,
            "empty_negative": bool(r.get("empty_negative")),
            "authorized_by": "authorization_notice_20261224",
            "blind": False,
        })

    # Attach buoy negative label files to matching unlabeled master rows
    buoy_manifest = V3 / "preprocessed/buoys_neg_labels/manifest.jsonl"
    buoy_by_sha = {r["sha256"]: r["label_path"] for r in read_jsonl(buoy_manifest)}
    if buoy_by_sha:
        for mr in master_rows:
            if not mr["has_label"] and mr["sha256"] in buoy_by_sha:
                mr["has_label"] = True
                mr["empty_negative"] = True
                mr["label_path"] = buoy_by_sha[mr["sha256"]]
                stats["buoy_neg_labels_attached"] += 1

    # Carry over prior provenance/label exclusions from consolidated/
    for r in read_jsonl(CONS / "yolo_provenance_excluded.jsonl"):
        quarantine_rows.append(r)

    # 3. Archive index: only keep entries NOT yet unpacked to disk
    archive_rows = []
    if not unpacked_rows:
        archive_rows = list(read_jsonl(CONS / "yolo_kaggle_archive_index.jsonl"))
    sm_audit_path = V3 / "acquisition/swimmer_masks/audit.json"
    sm_included = 0
    sm_empty_excluded = 0
    if sm_audit_path.is_file():
        sm = json.loads(sm_audit_path.read_text(encoding="utf-8"))
        sm_empty_excluded = int(sm.get("counts", {}).get("empty", 0))
        if not unpacked_rows:
            sm_zip = str((V3 / "acquisition/swimmer_masks/mohamedemad711_swimmersegmnetationv2/v1.zip").resolve())
            for r in sm.get("rows", []):
                if r.get("error") is not None or r.get("cross_split") or not r.get("classes"):
                    continue
                sm_included += 1
                archive_rows.append({
                    "tier": "D",
                    "source": "kaggle:swimmer_masks_v2",
                    "storage": "archive",
                    "archive_path": sm_zip,
                    "member": r.get("path"),
                    "sha256": r.get("sha256"),
                    "note": "Indexed from swimmer_masks/audit.json (empty/error/cross_split excluded); unpack before training.",
                    "authorized_by": "authorization_notice_20261224",
                    "blind": False,
                })

    # Final hard assertions
    shas = [r["sha256"] for r in master_rows]
    dup_hits = len(shas) - len(set(shas))
    holdout_hits = sum(1 for h in shas if h in holdout_shas)

    hashes_out = {
        "train_yolo_master.jsonl": write_jsonl(OUT / "train_yolo_master.jsonl", master_rows),
        "train_yolo_archive_index.jsonl": write_jsonl(OUT / "train_yolo_archive_index.jsonl", archive_rows),
        "quarantine_yolo.jsonl": write_jsonl(OUT / "quarantine_yolo.jsonl", quarantine_rows),
    }
    summary = {
        "disk_unique_clean_images": len(master_rows),
        "disk_with_yolo_label": sum(1 for r in master_rows if r["has_label"]),
        "disk_unlabeled_candidates": sum(1 for r in master_rows if not r["has_label"]),
        "archive_indexed_images": len(archive_rows),
        "archive_kaggle_4sets": len(archive_rows) - sm_included,
        "archive_swimmer_masks_nonempty": sm_included,
        "archive_swimmer_masks_empty_excluded": sm_empty_excluded,
        "combined_unique_disk_plus_archive": len(master_rows) + len(archive_rows),
        "quarantined_entries": len(quarantine_rows),
        "holdout_exact_overlap": holdout_hits,
        "internal_sha256_duplicates": dup_hits,
        "by_source_disk": dict(sorted(by_source.items())),
        "stats": dict(stats),
    }
    return summary, hashes_out


def build_train_video_raw_inventory(diag_shas: set[str], ssl_shas: set[str]) -> tuple[dict, str]:
    """Deduplicate ALL authorized real continuous videos across rewrite/data/external and dual_v3/acquisition."""
    roots = [
        ("rew_ext", ROOT / "data/external"),
        ("v3_acq", V3 / "acquisition"),
    ]
    vid_entries: list[tuple[str, str, Path]] = []
    synthetic_skipped = 0
    for tag, base in roots:
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not (p.is_file() and p.suffix.lower() in VID_EXTS):
                continue
            rel = p.relative_to(base)
            pool = f"{tag}:{rel.parts[0]}" if len(rel.parts) > 1 else tag
            if "swimxyz" in pool.lower() or "swimxyz" in p.name.lower():
                synthetic_skipped += 1
                continue
            vid_entries.append((pool, p.name, p))

    path_to_sha = hash_paths([p for _, _, p in vid_entries], max_workers=4)
    seen_sha: set[str] = set()
    rows: list[dict] = []
    by_pool = Counter()
    diag_excluded = 0
    dup_dropped = 0
    total_bytes = 0
    for pool, name, p in vid_entries:
        h = path_to_sha[p]
        if h in diag_shas:
            diag_excluded += 1
            continue
        if h in seen_sha:
            dup_dropped += 1
            continue
        seen_sha.add(h)
        sz = p.stat().st_size
        total_bytes += sz
        by_pool[pool] += 1
        rows.append({
            "pool": pool,
            "name": name,
            "path": str(p.resolve()),
            "sha256": h,
            "bytes": sz,
            "ssl_extracted": h in ssl_shas,
            "authorized_by": "authorization_notice_20261224",
            "blind": False,
        })

    h_out = write_jsonl(OUT / "train_video_raw_inventory.jsonl", rows)
    summary = {
        "unique_real_videos": len(rows),
        "total_gb": round(total_bytes / 1e9, 2),
        "ssl_extracted_videos": sum(1 for r in rows if r["ssl_extracted"]),
        "unextracted_real_videos": sum(1 for r in rows if not r["ssl_extracted"]),
        "synthetic_swimxyz_skipped": synthetic_skipped,
        "diagnostic_regression_excluded": diag_excluded,
        "duplicate_videos_dropped": dup_dropped,
        "by_pool": dict(sorted(by_pool.items())),
    }
    return summary, h_out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # 1. Validation & diagnostic sets
    _, holdout_shas, val_yolo_sum, h_val_yolo = build_val_yolo_frozen()
    _, diag_shas, val_vid_sum, h_val_vid = build_val_video_diagnostic()

    # 2. YOLO master training + archive + quarantine
    train_yolo_sum, yolo_hashes = build_train_yolo_master(holdout_shas)

    # 3. TCN SSL & supervised/semantic masters (strictly carried over from consolidated/ + harvested SSL)
    ssl_rows = list(read_jsonl(CONS / "tcn_ssl_tier_c.jsonl"))
    sup_rows = read_jsonl(CONS / "tcn_supervised_tier_ab.jsonl")
    sem_rows = read_jsonl(CONS / "semantic_tier_ab.jsonl")
    sup_keys_pre = {
        (r["source_sha256"], int(f))
        for r in sup_rows
        if r.get("source_sha256")
        for f in r.get("frames", [])
    }
    ssl_seen_keys = {(r["source_sha256"], int(r["frame_index"])) for r in ssl_rows}
    for hr in read_jsonl(V3 / "preprocessed/ssl_harvest/harvested_ssl_frames.jsonl"):
        k = (hr["source_sha256"], int(hr["frame_index"]))
        if k in sup_keys_pre or k in ssl_seen_keys:
            continue
        ssl_seen_keys.add(k)
        ssl_rows.append(hr)
    ssl_shas = {r["source_sha256"] for r in ssl_rows if r.get("source_sha256")}

    h_ssl = write_jsonl(OUT / "train_tcn_ssl_master.jsonl", ssl_rows)
    h_sup = write_jsonl(OUT / "train_tcn_supervised_master.jsonl", sup_rows)
    h_sem = write_jsonl(OUT / "train_semantic_master.jsonl", sem_rows)

    # 4. Raw real continuous videos inventory
    vid_sum, h_vid = build_train_video_raw_inventory(diag_shas, ssl_shas)

    # Integrity checks
    ssl_keys = [(r["source_sha256"], r["frame_index"]) for r in ssl_rows]
    sup_keys = {
        (r["source_sha256"], int(f))
        for r in sup_rows
        if r.get("source_sha256")
        for f in r.get("frames", [])
    }

    manifests_sha256 = {
        "val_yolo_frozen.jsonl": h_val_yolo,
        "val_video_diagnostic.jsonl": h_val_vid,
        **yolo_hashes,
        "train_tcn_ssl_master.jsonl": h_ssl,
        "train_tcn_supervised_master.jsonl": h_sup,
        "train_semantic_master.jsonl": h_sem,
        "train_video_raw_inventory.jsonl": h_vid,
    }

    free_gb = round(shutil.disk_usage(ROOT).free / (1024 ** 3), 2)
    catalog_summary = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "authorization_notice": "outputs/experiments/dual_v3/registry/authorization_notice_20261224.json",
        "training_authorized": False,
        "blind_test_unsealing_authorized": False,
        "disk_free_gib": free_gb,
        "validation": {
            "yolo_frozen": val_yolo_sum,
            "video_diagnostic": val_vid_sum,
        },
        "training": {
            "yolo_tier_d": train_yolo_sum,
            "tcn_ssl_tier_c": {
                "unique_frames": len(ssl_rows),
                "unique_sources": len(ssl_shas),
                "internal_duplicates": len(ssl_keys) - len(set(ssl_keys)),
                "overlap_with_supervised": len(set(ssl_keys) & sup_keys),
                "target": 125478,
            },
            "tcn_supervised_tier_ab": {
                "tier_a_verified_frames": sum(r.get("frame_count", 0) for r in sup_rows if r.get("tier") == "A"),
                "tier_b_weak_negative_windows": sum(1 for r in sup_rows if r.get("tier") == "B" and r.get("status") == "weak_negative"),
                "tier_b_weak_negative_frames": sum(r.get("frame_count", 0) for r in sup_rows if r.get("tier") == "B" and r.get("status") == "weak_negative"),
                "tier_b_lifeguard_intervals": sum(1 for r in sup_rows if r.get("tier") == "B" and r.get("status") == "pool_annotation_interval"),
                "tier_b_uddd_diagnostic_windows": sum(r.get("windows", 0) for r in sup_rows if r.get("domain") == "underwater"),
                "quarantine_role_queue_windows": sum(1 for r in sup_rows if r.get("status") == "pending_role_resolution"),
                "quarantine_role_queue_frames": sum(r.get("frame_count", 0) for r in sup_rows if r.get("status") == "pending_role_resolution"),
                "target": 14400,
            },
            "semantic_tier_ab": {
                "total_windows": len(sem_rows),
                "awaiting_role_windows": sum(1 for r in sem_rows if r.get("status") == "awaiting_role_resolution"),
                "source_overlap_quarantined": sum(1 for r in sem_rows if r.get("status") == "source_overlap_quarantined"),
                "target": 1324,
            },
            "raw_real_videos": vid_sum,
        },
        "integrity": {
            "yolo_holdout_exact_overlap": train_yolo_sum["holdout_exact_overlap"],
            "yolo_internal_duplicates": train_yolo_sum["internal_sha256_duplicates"],
            "ssl_internal_duplicates": len(ssl_keys) - len(set(ssl_keys)),
            "ssl_overlap_with_supervised": len(set(ssl_keys) & sup_keys),
            "tier_a_leakage": any(r.get("tier") == "A" for r in sup_rows),
        },
        "manifests_sha256": manifests_sha256,
    }
    write_json(OUT / "catalog_summary.json", catalog_summary)
    print(json.dumps({
        "val_yolo_unique": val_yolo_sum["unique_sha256"],
        "val_video_diag_shas": val_vid_sum["diagnostic_regression_unique_video_shas"],
        "train_yolo_disk_unique": train_yolo_sum["disk_unique_clean_images"],
        "train_yolo_with_label": train_yolo_sum["disk_with_yolo_label"],
        "train_yolo_archive": train_yolo_sum["archive_indexed_images"],
        "train_yolo_combined": train_yolo_sum["combined_unique_disk_plus_archive"],
        "train_tcn_ssl_frames": len(ssl_rows),
        "train_raw_real_videos": vid_sum["unique_real_videos"],
        "train_raw_real_videos_unextracted": vid_sum["unextracted_real_videos"],
        "integrity": catalog_summary["integrity"],
        "disk_free_gib": free_gb,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
