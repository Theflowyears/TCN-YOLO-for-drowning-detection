"""Consolidate authorized local datasets into clean Tier A/B/C/D JSONL manifests.

Reads existing audit and acquisition artifacts under outputs/experiments/dual_v3/
and writes new manifests exclusively under:
    outputs/experiments/dual_v3/registry/consolidated/

Does NOT start training, tuning, blind-test unsealing, or modify default models.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "outputs/experiments/dual_v3"
REG = V3 / "registry"
OUT = REG / "consolidated"
AUTH_NOTICE = REG / "authorization_notice_20261224.json"
EX = ROOT / "outputs/experiments"
DET_DATA = ROOT.parent / "drone-rescue-detection/data"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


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
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, obj: dict) -> str:
    text = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_holdout_sha256s() -> tuple[dict[str, str], dict[str, int]]:
    """Hash project val and upstream val/valid/test images to guarantee 0 exact overlap."""
    targets: list[tuple[str, Path]] = []
    for domain in ("aerial", "surface"):
        list_file = EX / f"joint_1216/detection_v8/{domain}_val.txt"
        if list_file.is_file():
            for line in list_file.read_text(encoding="utf-8-sig").splitlines():
                p = Path(line.strip())
                if line.strip() and p.is_file():
                    targets.append((f"project_{domain}", p))
    for folder in ("external/skpalu/images", "raw/traindata2/images", "raw/drowing(DST1005)/images"):
        base = DET_DATA / folder
        if not base.is_dir():
            continue
        for split in ("val", "valid", "test", "validation"):
            sd = base / split
            if not sd.is_dir():
                continue
            for p in sorted(sd.rglob("*")):
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    targets.append((f"upstream_{split}", p))

    counts = Counter()
    for pool, _ in targets:
        counts[pool] += 1

    def _hash(item: tuple[str, Path]) -> tuple[str, str, str]:
        pool, p = item
        return pool, str(p), sha256_file(p)

    holdout_map: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for pool, pstr, h in ex.map(_hash, targets):
            holdout_map.setdefault(h, f"{pool}:{pstr}")

    return holdout_map, dict(counts)


def build_tier_d(holdout_shas: dict[str, str], holdout_counts: dict[str, int]) -> tuple[dict, dict[str, str]]:
    """Consolidate authorized Tier D (YOLO detection) images."""
    seen_sha: set[str] = set()
    tier_d_rows: list[dict] = []
    provenance_excluded: list[dict] = []
    stats = {
        "legacy_total": 0,
        "legacy_included": 0,
        "legacy_excluded_exact_holdout": 0,
        "legacy_excluded_provenance": 0,
        "legacy_excluded_label_error": 0,
        "legacy_dedup_dropped": 0,
        "legacy_empty_negative_kept": 0,
        "legacy_near_dup_flagged": 0,
        "sea_total": 0,
        "sea_included": 0,
        "sea_excluded_holdout": 0,
        "sea_dedup_dropped": 0,
        "afo_total": 0,
        "afo_included": 0,
        "afo_excluded_holdout": 0,
        "afo_dedup_dropped": 0,
        "kaggle_archive_images_total": 0,
        "kaggle_archive_by_dataset": {},
        "kaggle_skipped_irrelevant": 0,
        "kaggle_hydro_conflicting_boxes_flagged": 0,
    }
    by_source = Counter()

    # 1. Legacy 7,807 audited images
    audit_rows = read_jsonl(REG / "reset_detector/audit.jsonl")
    stats["legacy_total"] = len(audit_rows)
    for row in audit_rows:
        h = row["sha256"]
        disp = row.get("disposition", "")
        if disp == "exclude_exact" or h in holdout_shas:
            stats["legacy_excluded_exact_holdout"] += 1
            continue
        if disp == "exclude_provenance":
            stats["legacy_excluded_provenance"] += 1
            provenance_excluded.append({
                "path": row["path"],
                "sha256": h,
                "pool": row.get("pool", "legacy"),
                "flags": row.get("flags", []),
                "reason": "exclude_provenance",
            })
            continue
        issues = set(row.get("label_issues") or [])
        hard_label_errors = issues - {"empty_check_negative"}
        if hard_label_errors:
            stats["legacy_excluded_label_error"] += 1
            provenance_excluded.append({
                "path": row["path"],
                "sha256": h,
                "pool": row.get("pool", "legacy"),
                "label_issues": sorted(issues),
                "reason": "hard_label_issue",
            })
            continue
        if h in seen_sha:
            stats["legacy_dedup_dropped"] += 1
            continue
        seen_sha.add(h)
        is_empty_neg = "empty_check_negative" in issues
        near_dup = bool(row.get("nearest"))
        if is_empty_neg:
            stats["legacy_empty_negative_kept"] += 1
        if near_dup:
            stats["legacy_near_dup_flagged"] += 1
        src = f"legacy:{row.get('pool', 'other_train')}"
        by_source[src] += 1
        stats["legacy_included"] += 1
        tier_d_rows.append({
            "tier": "D",
            "source": src,
            "storage": "disk",
            "path": row["path"],
            "sha256": h,
            "label_sha256": row.get("label_sha256"),
            "empty_negative": is_empty_neg,
            "near_dup_flagged": near_dup,
            "authorized_by": "authorization_notice_20261224",
            "blind": False,
        })

    # 2. SeaDronesSee downloaded pool (5,411 images with precomputed sha256)
    sea_dir = V3 / "acquisition/sea"
    if sea_dir.is_dir():
        sea_meta = sorted(p for p in sea_dir.glob("*.json") if p.stem.isdigit())
        stats["sea_total"] = len(sea_meta)
        for mp in sea_meta:
            m = json.loads(mp.read_text(encoding="utf-8"))
            h = m.get("sha256")
            if not h:
                continue
            if h in holdout_shas:
                stats["sea_excluded_holdout"] += 1
                continue
            if h in seen_sha:
                stats["sea_dedup_dropped"] += 1
                continue
            seen_sha.add(h)
            stats["sea_included"] += 1
            by_source["sea_drones_see"] += 1
            tier_d_rows.append({
                "tier": "D",
                "source": "sea_drones_see",
                "storage": "disk",
                "path": str((ROOT / m["path"]).resolve()),
                "sha256": h,
                "label_sha256": m.get("label_sha256"),
                "box_count": len(m.get("boxes") or []),
                "empty_negative": len(m.get("boxes") or []) == 0,
                "near_dup_flagged": False,
                "authorized_by": "authorization_notice_20261224",
                "blind": False,
            })

    # 3. data/external/afo_person_sample
    afo_dir = ROOT / "data/external/afo_person_sample"
    if afo_dir.is_dir():
        afo_imgs = sorted(p for p in afo_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
        stats["afo_total"] = len(afo_imgs)
        with ThreadPoolExecutor(max_workers=4) as ex:
            hashes = list(ex.map(sha256_file, afo_imgs))
        for p, h in zip(afo_imgs, hashes):
            if h in holdout_shas:
                stats["afo_excluded_holdout"] += 1
                continue
            if h in seen_sha:
                stats["afo_dedup_dropped"] += 1
                continue
            seen_sha.add(h)
            stats["afo_included"] += 1
            by_source["afo_person_sample"] += 1
            tier_d_rows.append({
                "tier": "D",
                "source": "afo_person_sample",
                "storage": "disk",
                "path": str(p.resolve()),
                "sha256": h,
                "label_sha256": None,
                "empty_negative": False,
                "near_dup_flagged": False,
                "authorized_by": "authorization_notice_20261224",
                "blind": False,
            })

    # 4. Kaggle downloaded archives (indexed from v1.audit.json + v1.groups.json without unpacking)
    kaggle_dir = V3 / "acquisition/kaggle"
    kaggle_archive_rows: list[dict] = []
    if kaggle_dir.is_dir():
        for ksub in sorted(kaggle_dir.iterdir()):
            if not ksub.is_dir():
                continue
            if "bhushankumarkashyap" in ksub.name:
                stats["kaggle_skipped_irrelevant"] += 1
                continue
            audit_p = ksub / "v1.audit.json"
            groups_p = ksub / "v1.groups.json"
            if not (audit_p.is_file() and groups_p.is_file()):
                continue
            kaudit = json.loads(audit_p.read_text(encoding="utf-8"))
            kgroups = json.loads(groups_p.read_text(encoding="utf-8"))
            ref = kaudit.get("ref", ksub.name)
            cnt = 0
            unresolved_ids = sorted(int(k) for k in (kaudit.get("class_conflicts") or {}).keys())
            if unresolved_ids:
                stats["kaggle_hydro_conflicting_boxes_flagged"] += (
                    kaudit.get("counts", {}).get("unresolved_id_1", 0)
                    + kaudit.get("counts", {}).get("unresolved_id_3", 0)
                )
            for gname, members in kgroups.items():
                for member in members:
                    cnt += 1
                    kaggle_archive_rows.append({
                        "tier": "D",
                        "source": f"kaggle:{ref}",
                        "storage": "archive",
                        "archive_path": str((ksub / "v1.zip").resolve()),
                        "member": member,
                        "name_group": gname,
                        "sha256": None,
                        "unresolved_class_ids": unresolved_ids,
                        "note": "Indexed from archive audit; unpack and per-file SHA-256 verify before detector training.",
                        "authorized_by": "authorization_notice_20261224",
                        "blind": False,
                    })
            stats["kaggle_archive_by_dataset"][ref] = cnt
            stats["kaggle_archive_images_total"] += cnt

    # Verify zero exact holdout overlap for all disk-hashed Tier D rows
    holdout_hits = sum(1 for r in tier_d_rows if r["sha256"] in holdout_shas)
    disk_shas = [r["sha256"] for r in tier_d_rows]
    dup_hits = len(disk_shas) - len(set(disk_shas))

    # Write outputs
    hashes_out = {
        "yolo_tier_d.jsonl": write_jsonl(OUT / "yolo_tier_d.jsonl", tier_d_rows),
        "yolo_kaggle_archive_index.jsonl": write_jsonl(OUT / "yolo_kaggle_archive_index.jsonl", kaggle_archive_rows),
        "yolo_provenance_excluded.jsonl": write_jsonl(OUT / "yolo_provenance_excluded.jsonl", provenance_excluded),
    }

    total_disk_unique = len(tier_d_rows)
    total_with_archive = total_disk_unique + stats["kaggle_archive_images_total"]
    summary = {
        "tier": "D",
        "purpose": "YOLO person/water-context detection (not drowning-role supervision)",
        "authorized_by": "outputs/experiments/dual_v3/registry/authorization_notice_20261224.json",
        "holdout_reference_counts": holdout_counts,
        "holdout_exact_overlap_in_tier_d": holdout_hits,
        "internal_sha256_duplicates_in_tier_d": dup_hits,
        "disk_unique_clean_images": total_disk_unique,
        "archive_indexed_images_pending_unpack_hash": stats["kaggle_archive_images_total"],
        "combined_clean_plus_archive": total_with_archive,
        "provenance_and_label_excluded": len(provenance_excluded),
        "by_source_disk": dict(sorted(by_source.items())),
        "stats": stats,
        "targets": {
            "intermediate_target": 16000,
            "formal_target": 65403,
            "disk_gap_to_intermediate": max(0, 16000 - total_disk_unique),
            "combined_gap_to_intermediate": max(0, 16000 - total_with_archive),
            "combined_gap_to_formal": max(0, 65403 - total_with_archive),
        },
        "files_sha256": hashes_out,
    }
    hashes_out["yolo_summary.json"] = write_json(OUT / "yolo_summary.json", summary)
    return summary, hashes_out


def greedy_5fold_balance(group_counts: dict[str, int]) -> dict:
    """Assign groups to 5 folds by descending size and compute max single-group train share."""
    if len(group_counts) < 5:
        return {
            "num_groups": len(group_counts),
            "folds": [],
            "max_train_group_share": 1.0 if group_counts else 0.0,
            "meets_15pct_rule": False,
        }
    folds: list[list[str]] = [[] for _ in range(5)]
    fold_totals = [0] * 5
    for g, cnt in sorted(group_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        i = min(range(5), key=lambda k: fold_totals[k])
        folds[i].append(g)
        fold_totals[i] += cnt
    total_all = sum(group_counts.values())
    fold_info = []
    worst_share = 0.0
    for i in range(5):
        held = set(folds[i])
        train_groups = {g: c for g, c in group_counts.items() if g not in held}
        train_total = sum(train_groups.values())
        max_share = (max(train_groups.values()) / train_total) if train_total else 1.0
        worst_share = max(worst_share, max_share)
        fold_info.append({
            "fold": i,
            "held_groups": len(held),
            "held_frames": fold_totals[i],
            "train_frames": train_total,
            "max_single_group_share": round(max_share, 6),
        })
    return {
        "num_groups": len(group_counts),
        "total_frames": total_all,
        "folds": fold_info,
        "max_train_group_share": round(worst_share, 6),
        "meets_15pct_rule": worst_share <= 0.15,
    }


def build_tier_ab() -> tuple[list[dict], list[dict], dict, dict[str, str]]:
    """Build strictly separated Tier A / Tier B / Pending-Role manifests."""
    tcn_ab_rows: list[dict] = []
    semantic_rows: list[dict] = []

    # Tier B weak negative: 50698758 N06 intentional back float (5 windows, 80 frames)
    for w in read_jsonl(REG / "reset_strip_review/weak_N06.jsonl"):
        frames = [int(o["frame"]) for o in w.get("observations", [])]
        tcn_ab_rows.append({
            "tier": "B",
            "status": "weak_negative",
            "domain": w.get("domain", "pool"),
            "source_sha256": w["source"],
            "source_group": w.get("group", f"commons:{w.get('video', 'unknown')}"),
            "video": w.get("video"),
            "behavior": w.get("weak_behavior", "N06"),
            "weak_risk": w.get("weak_risk", 0),
            "frames": frames,
            "frame_count": len(frames),
            "rgb_allowed": False,
            "note": w.get("hold", "Instructional overlay excludes RGB; motion-only weak negative."),
            "authorized_by": "authorization_notice_20261224",
            "blind": False,
        })

    # Tier B pool annotation intervals: Lifeguard (65 intervals, 41 drown / 24 swim, deduped vs Hydro-Knight)
    for itv in read_jsonl(V3 / "acquisition/reset_lifeguard/intervals.jsonl"):
        tcn_ab_rows.append({
            "tier": "B",
            "status": "pool_annotation_interval",
            "domain": "pool",
            "source_sha256": None,
            "source_group": f"lifeguard:{itv['source']}",
            "clip": itv.get("clip"),
            "behavior": itv.get("label"),
            "frame_first": itv.get("first"),
            "frame_last": itv.get("last"),
            "frame_count": itv.get("frames", 0),
            "frames": [],
            "hydro_source_overlap": bool(itv.get("hydro_source_overlap")),
            "note": "Annotation-only interval; continuous identity/role not publisher-verified.",
            "authorized_by": "authorization_notice_20261224",
            "blind": False,
        })

    # Tier B underwater diagnostic-only: UDDD
    uddd_inv_path = V3 / "motion/UDDD_index/inventory.json"
    if uddd_inv_path.is_file():
        uddd = json.loads(uddd_inv_path.read_text(encoding="utf-8"))
        tcn_ab_rows.append({
            "tier": "B",
            "status": "diagnostic_only",
            "domain": "underwater",
            "source_sha256": uddd.get("source"),
            "source_group": "uddd:publisher_train_only",
            "windows": uddd.get("windows", 0),
            "used_images": uddd.get("used_images", 0),
            "frames": [],
            "frame_count": 0,
            "note": "Underwater image-index order only; not drone surface/aerial evidence.",
            "authorized_by": "authorization_notice_20261224",
            "blind": False,
        })

    # Pending role resolution (explicitly NOT Tier A): 34 role_queue windows (362 frames)
    for rq in read_jsonl(REG / "reset_history/role_queue.jsonl"):
        tcn_ab_rows.append({
            "tier": "quarantine",
            "status": "pending_role_resolution",
            "domain": rq.get("view", "unknown"),
            "source_sha256": rq["source_sha256"],
            "source_group": f"history:{rq['source_sha256'][:12]}",
            "window": rq.get("window"),
            "track": rq.get("track"),
            "frames": [int(f) for f in rq.get("frames", [])],
            "frame_count": len(rq.get("frames", [])),
            "action": rq.get("action"),
            "note": "Geometry-valid candidate awaiting victim/rescuer role resolution.",
            "authorized_by": "authorization_notice_20261224",
            "blind": False,
        })

    # Pending role resolution: reset_collision chains with length >= 16
    chains_16 = [c for c in read_jsonl(REG / "reset_collision/chains.jsonl") if c.get("length", 0) >= 16]
    chain_summary_path = REG / "reset_collision/chain_summary.json"
    chains_at_least_16 = 0
    if chain_summary_path.is_file():
        cs = json.loads(chain_summary_path.read_text(encoding="utf-8"))
        chains_at_least_16 = int(cs.get("at_least_16", 0))

    # Semantic candidates: 37 windows (23 source_overlap quarantined, 14 awaiting role)
    sem_overlap_srcs = set()
    sem_summary_path = REG / "reset_semantic_candidates/summary.json"
    sem_summary = json.loads(sem_summary_path.read_text(encoding="utf-8")) if sem_summary_path.is_file() else {}
    for w in read_jsonl(REG / "reset_semantic_candidates/windows.jsonl"):
        issues = w.get("issues") or []
        has_overlap = "source_overlap" in issues
        if has_overlap:
            sem_overlap_srcs.add(w.get("source"))
        semantic_rows.append({
            "tier": "quarantine" if has_overlap else "pending_role",
            "status": "source_overlap_quarantined" if has_overlap else "awaiting_role_resolution",
            "source_sha256": w.get("source"),
            "source_group": w.get("group"),
            "video": w.get("video"),
            "segment": w.get("segment"),
            "frames": [int(f) for f in w.get("frames", [])],
            "frame_count": len(w.get("frames", [])),
            "issues": issues,
            "authorized_by": "authorization_notice_20261224",
            "blind": False,
        })

    hashes_out = {
        "tcn_supervised_tier_ab.jsonl": write_jsonl(OUT / "tcn_supervised_tier_ab.jsonl", tcn_ab_rows),
        "semantic_tier_ab.jsonl": write_jsonl(OUT / "semantic_tier_ab.jsonl", semantic_rows),
    }

    tier_counts = Counter(r["tier"] for r in tcn_ab_rows)
    sem_counts = Counter(r["status"] for r in semantic_rows)
    summary = {
        "tier_a_verified_supervised_frames": 0,
        "tier_b_weak_negative_windows": sum(1 for r in tcn_ab_rows if r["tier"] == "B" and r["status"] == "weak_negative"),
        "tier_b_weak_negative_frames": sum(r["frame_count"] for r in tcn_ab_rows if r["tier"] == "B" and r["status"] == "weak_negative"),
        "tier_b_lifeguard_intervals": sum(1 for r in tcn_ab_rows if r["tier"] == "B" and r["status"] == "pool_annotation_interval"),
        "tier_b_lifeguard_drown_intervals": sum(1 for r in tcn_ab_rows if r["tier"] == "B" and r.get("behavior") == "drown"),
        "tier_b_lifeguard_swim_intervals": sum(1 for r in tcn_ab_rows if r["tier"] == "B" and r.get("behavior") == "swim"),
        "tier_b_uddd_diagnostic_windows": sum(r.get("windows", 0) for r in tcn_ab_rows if r.get("domain") == "underwater"),
        "quarantine_role_queue_windows": sum(1 for r in tcn_ab_rows if r["status"] == "pending_role_resolution"),
        "quarantine_role_queue_frames": sum(r["frame_count"] for r in tcn_ab_rows if r["status"] == "pending_role_resolution"),
        "reset_collision_chains_at_least_16": chains_at_least_16,
        "reset_collision_chain_rows_found": len(chains_16),
        "tcn_records_by_tier": dict(tier_counts),
        "semantic_windows_total": len(semantic_rows),
        "semantic_by_status": dict(sem_counts),
        "semantic_upstream_summary": sem_summary,
        "targets": {
            "tcn_supervised_formal_frames": 14400,
            "tcn_supervised_tier_a_gap": 14400,
            "semantic_formal_windows": 1324,
            "semantic_verified_gap": 1324,
        },
        "files_sha256": hashes_out,
    }
    return tcn_ab_rows, semantic_rows, summary, hashes_out


def build_tier_c(tcn_ab_rows: list[dict]) -> tuple[dict, dict[str, str]]:
    """Consolidate authorized real-video Tier C (TCN SSL) frames, excluding synthetic & Tier A/B overlap."""
    sup_keys: set[tuple[str, int]] = set()
    for r in tcn_ab_rows:
        src = r.get("source_sha256")
        if src:
            for f in r.get("frames", []):
                sup_keys.add((src, int(f)))

    seen_keys: set[tuple[str, int]] = set()
    tier_c_rows: list[dict] = []
    synthetic_excluded = 0
    sup_overlap_dropped = 0
    dup_dropped = 0
    by_source = Counter()
    group_counts = Counter()

    def _add_frame(src_sha: str, frame_idx: int, group: str, pool: str, day: str | None = None) -> None:
        nonlocal synthetic_excluded, sup_overlap_dropped, dup_dropped
        if "swimxyz" in group.lower() or "swimxyz" in pool.lower():
            synthetic_excluded += 1
            return
        key = (src_sha, int(frame_idx))
        if key in sup_keys:
            sup_overlap_dropped += 1
            return
        if key in seen_keys:
            dup_dropped += 1
            return
        seen_keys.add(key)
        by_source[pool] += 1
        group_counts[group] += 1
        tier_c_rows.append({
            "tier": "C",
            "pool": pool,
            "source_sha256": src_sha,
            "source_group": group,
            "day": day,
            "frame_index": int(frame_idx),
            "authorized_by": "authorization_notice_20261224",
            "blind": False,
        })

    # 1. E23i DVIDS SSL sources (49 sources, 8,864 frames)
    for row in read_jsonl(REG / "reset_inventory/ssl_sources.jsonl"):
        src_sha = row["sha256"]
        day = row.get("day") or "unknown"
        group = f"dvids_day:{day}"
        for f in row.get("frames", []):
            _add_frame(src_sha, int(f), group, "dvids_e23i_ssl", day=day)

    # 2. MOBDrone real aerial video windows (40 clips, 17,472 frames, 1 source group)
    for row in read_jsonl(V3 / "pretraining/mob/candidate_windows.jsonl"):
        src_sha = row["sha256"]
        group = row.get("group", "mobdrone:official_training")
        for f in row.get("frames", []):
            _add_frame(src_sha, int(f), group, "mobdrone_ssl")

    # 3. reset_track_ssl candidate windows (40 windows, 640 frames)
    for row in read_jsonl(REG / "reset_track_ssl/windows.jsonl"):
        src_sha = row["source"]
        day = row.get("day") or "unknown"
        group = f"dvids_day:{day}"
        for f in row.get("frames", []):
            _add_frame(src_sha, int(f), group, "reset_track_ssl", day=day)

    # Sanity checks
    keys = [(r["source_sha256"], r["frame_index"]) for r in tier_c_rows]
    internal_dups = len(keys) - len(set(keys))
    sup_overlap_final = sum(1 for k in keys if k in sup_keys)
    balance_all = greedy_5fold_balance(dict(group_counts))

    # Also compute balance excluding MOBDrone single giant group
    dvids_only_groups = {g: c for g, c in group_counts.items() if g != "mobdrone:official_training"}
    balance_dvids = greedy_5fold_balance(dvids_only_groups)

    hashes_out = {
        "tcn_ssl_tier_c.jsonl": write_jsonl(OUT / "tcn_ssl_tier_c.jsonl", tier_c_rows),
    }

    summary = {
        "tier": "C",
        "purpose": "TCN self-supervised motion pretraining (real continuous videos only; synthetic excluded)",
        "authorized_by": "outputs/experiments/dual_v3/registry/authorization_notice_20261224.json",
        "unique_frames": len(tier_c_rows),
        "unique_sources": len({r["source_sha256"] for r in tier_c_rows}),
        "unique_groups": len(group_counts),
        "by_pool": dict(sorted(by_source.items())),
        "internal_frame_duplicates": internal_dups,
        "overlap_with_tier_ab_supervised": sup_overlap_final,
        "sup_overlap_dropped_during_build": sup_overlap_dropped,
        "duplicate_frames_dropped_during_build": dup_dropped,
        "synthetic_excluded": synthetic_excluded,
        "five_fold_balance_all_groups": balance_all,
        "five_fold_balance_dvids_only": balance_dvids,
        "targets": {
            "formal_target": 125478,
            "remaining_gap": max(0, 125478 - len(tier_c_rows)),
        },
        "files_sha256": hashes_out,
    }
    hashes_out["ssl_summary.json"] = write_json(OUT / "ssl_summary.json", summary)
    return summary, hashes_out


def main() -> None:
    if not AUTH_NOTICE.is_file():
        raise FileNotFoundError(f"Missing authorization notice: {AUTH_NOTICE}")
    OUT.mkdir(parents=True, exist_ok=True)
    auth = json.loads(AUTH_NOTICE.read_text(encoding="utf-8"))
    if not auth.get("local_processing_authorized"):
        raise ValueError("Authorization notice does not authorize local processing.")

    holdout_shas, holdout_counts = load_holdout_sha256s()
    yolo_summary, yolo_hashes = build_tier_d(holdout_shas, holdout_counts)
    tcn_ab_rows, _, ab_summary, ab_hashes = build_tier_ab()
    ssl_summary, ssl_hashes = build_tier_c(tcn_ab_rows)

    all_hashes = {}
    all_hashes.update(yolo_hashes)
    all_hashes.update(ab_hashes)
    all_hashes.update(ssl_hashes)

    master = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "authorization_notice": str(AUTH_NOTICE.relative_to(ROOT).as_posix()),
        "authorization_notice_sha256": sha256_file(AUTH_NOTICE),
        "training_authorized": False,
        "blind_test_unsealing_authorized": False,
        "phase1_table": {
            "yolo_tier_d_disk_unique": yolo_summary["disk_unique_clean_images"],
            "yolo_tier_d_archive_pending_unpack": yolo_summary["archive_indexed_images_pending_unpack_hash"],
            "yolo_tier_d_combined": yolo_summary["combined_clean_plus_archive"],
            "yolo_intermediate_target": 16000,
            "yolo_formal_target": 65403,
            "tcn_ssl_tier_c_unique_frames": ssl_summary["unique_frames"],
            "tcn_ssl_target": 125478,
            "tcn_ssl_dvids_only_meets_15pct": ssl_summary["five_fold_balance_dvids_only"]["meets_15pct_rule"],
            "tcn_ssl_all_groups_meets_15pct": ssl_summary["five_fold_balance_all_groups"]["meets_15pct_rule"],
            "tcn_supervised_tier_a_frames": ab_summary["tier_a_verified_supervised_frames"],
            "tcn_supervised_tier_b_weak_neg_frames": ab_summary["tier_b_weak_negative_frames"],
            "tcn_supervised_tier_b_lifeguard_intervals": ab_summary["tier_b_lifeguard_intervals"],
            "tcn_supervised_target": 14400,
            "semantic_pending_role_windows": ab_summary["semantic_by_status"].get("awaiting_role_resolution", 0),
            "semantic_target": 1324,
            "blind_events": 0,
            "blind_target_events": 30,
        },
        "integrity": {
            "yolo_holdout_exact_overlap": yolo_summary["holdout_exact_overlap_in_tier_d"],
            "yolo_internal_duplicates": yolo_summary["internal_sha256_duplicates_in_tier_d"],
            "ssl_internal_duplicates": ssl_summary["internal_frame_duplicates"],
            "ssl_overlap_with_tier_ab": ssl_summary["overlap_with_tier_ab_supervised"],
            "ssl_synthetic_excluded": ssl_summary["synthetic_excluded"],
        },
        "manifests_sha256": all_hashes,
        "yolo_summary_ref": "yolo_summary.json",
        "ssl_summary_ref": "ssl_summary.json",
    }
    write_json(OUT / "master_summary.json", master)
    print(json.dumps(master["phase1_table"], ensure_ascii=False, indent=2))
    print(json.dumps(master["integrity"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
