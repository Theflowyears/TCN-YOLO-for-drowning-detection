"""Harvest existing real-video pretraining/*.pt motion caches into Tier C SSL records.

Reads:
  - outputs/experiments/dual_v3/pretraining/{dvids_extra,dvids_new,rescue_next,rescue_pool,rescue_surf,rescue_surf_medium,concurrent}/*.pt
  - outputs/experiments/dual_v3/registry/dataset_catalog/train_video_raw_inventory.jsonl
  - outputs/experiments/dual_v3/registry/dataset_catalog/val_video_diagnostic.jsonl
  - outputs/experiments/dual_v3/registry/dataset_catalog/train_tcn_ssl_master.jsonl
  - outputs/experiments/dual_v3/registry/dataset_catalog/train_tcn_supervised_master.jsonl

Writes strictly under:
  outputs/experiments/dual_v3/preprocessed/ssl_harvest/

No video re-decoding, no training, no modification of historical caches.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import torch

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "outputs/experiments/dual_v3"
PT_DIR = V3 / "pretraining"
CAT = V3 / "registry/dataset_catalog"
OUT = V3 / "preprocessed/ssl_harvest"

SUBDIRS = [
    "dvids_extra",
    "dvids_new",
    "rescue_next",
    "rescue_pool",
    "rescue_surf",
    "rescue_surf_medium",
    "concurrent",
]


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def greedy_5fold_balance(group_counts: dict[str, int]) -> dict:
    if len(group_counts) < 5:
        return {
            "num_groups": len(group_counts),
            "total_frames": sum(group_counts.values()),
            "max_train_group_share": 1.0 if group_counts else 0.0,
            "meets_15pct_rule": False,
        }
    folds: list[list[str]] = [[] for _ in range(5)]
    fold_totals = [0] * 5
    for g, cnt in sorted(group_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        i = min(range(5), key=lambda k: fold_totals[k])
        folds[i].append(g)
        fold_totals[i] += cnt
    worst_share = 0.0
    for i in range(5):
        held = set(folds[i])
        train_groups = {g: c for g, c in group_counts.items() if g not in held}
        train_total = sum(train_groups.values())
        if train_total:
            worst_share = max(worst_share, max(train_groups.values()) / train_total)
    return {
        "num_groups": len(group_counts),
        "total_frames": sum(group_counts.values()),
        "max_train_group_share": round(worst_share, 6),
        "meets_15pct_rule": worst_share <= 0.15,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    raw_vids = read_jsonl(CAT / "train_video_raw_inventory.jsonl")
    vid_by_sha = {r["sha256"]: r for r in raw_vids}
    vid_by_stem = {Path(r["name"]).stem: r for r in raw_vids}
    diag_shas = {r["video_sha256"] for r in read_jsonl(CAT / "val_video_diagnostic.jsonl") if r.get("video_sha256")}

    existing_ssl_rows = read_jsonl(CAT / "train_tcn_ssl_master.jsonl")
    existing_ssl_keys = {(r["source_sha256"], int(r["frame_index"])) for r in existing_ssl_rows}

    sup_rows = read_jsonl(CAT / "train_tcn_supervised_master.jsonl")
    sup_keys = {
        (r["source_sha256"], int(f))
        for r in sup_rows
        if r.get("source_sha256")
        for f in r.get("frames", [])
    }

    seen_new: set[tuple[str, int]] = set()
    harvested: list[dict] = []
    stats = Counter()
    by_subdir = Counter()
    by_view = Counter()
    new_sources: set[str] = set()

    for sub in SUBDIRS:
        sd = PT_DIR / sub
        if not sd.is_dir():
            continue
        for pt_path in sorted(sd.glob("*.pt")):
            stats["pt_files_scanned"] += 1
            try:
                td = torch.load(pt_path, map_location="cpu", weights_only=False)
            except Exception:
                stats["pt_load_errors"] += 1
                continue
            if not isinstance(td, dict) or not td.get("key") or not td.get("windows"):
                stats["pt_empty_or_invalid"] += 1
                continue
            key = td["key"]
            src_sha = None
            if isinstance(key, dict) and isinstance(key.get("source"), str) and len(key["source"]) == 64:
                src_sha = key["source"]
            elif isinstance(key, (tuple, list)) and isinstance(key[0], str) and key[0] in vid_by_sha:
                src_sha = key[0]
            if src_sha is None and pt_path.stem in vid_by_stem:
                src_sha = vid_by_stem[pt_path.stem]["sha256"]
            if not isinstance(src_sha, str) or len(src_sha) != 64:
                stats["pt_missing_sha"] += 1
                continue
            if src_sha in diag_shas:
                stats["skipped_diagnostic_video"] += 1
                continue
            vid_meta = vid_by_sha.get(src_sha)
            if vid_meta is None:
                stats["skipped_not_in_raw_inventory"] += 1
                continue
            pool = vid_meta.get("pool", f"harvest:{sub}")
            stem = Path(vid_meta["name"]).stem
            group = f"{pool}:{stem}"
            cache_rel = str(pt_path.relative_to(ROOT).as_posix())
            for w in td["windows"]:
                if not isinstance(w, dict) or not w.get("frames"):
                    continue
                view = w.get("view", "unknown")
                for f_idx in w["frames"]:
                    fi = int(f_idx)
                    k = (src_sha, fi)
                    if k in sup_keys:
                        stats["skipped_sup_overlap"] += 1
                        continue
                    if k in existing_ssl_keys:
                        stats["skipped_already_in_ssl"] += 1
                        continue
                    if k in seen_new:
                        stats["skipped_dup_within_harvest"] += 1
                        continue
                    seen_new.add(k)
                    new_sources.add(src_sha)
                    by_subdir[sub] += 1
                    by_view[view] += 1
                    harvested.append({
                        "tier": "C",
                        "pool": f"harvest:{sub}",
                        "source_sha256": src_sha,
                        "source_group": group,
                        "day": None,
                        "frame_index": fi,
                        "view": view,
                        "cache_path": cache_rel,
                        "authorized_by": "authorization_notice_20261224",
                        "blind": False,
                    })

    # Compute 5-fold balance for combined non-MOBDrone SSL frames
    combined_groups = Counter()
    for r in existing_ssl_rows:
        if r.get("source_group") != "mobdrone:official_training":
            combined_groups[r["source_group"]] += 1
    for r in harvested:
        combined_groups[r["source_group"]] += 1

    out_jsonl = OUT / "harvested_ssl_frames.jsonl"
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in harvested)
    out_jsonl.write_text(text, encoding="utf-8", newline="\n")

    summary = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "new_unique_frames": len(harvested),
        "new_unique_videos": len(new_sources),
        "by_subdir": dict(sorted(by_subdir.items())),
        "by_view": dict(sorted(by_view.items())),
        "stats": dict(stats),
        "combined_non_mobdrone_balance": greedy_5fold_balance(dict(combined_groups)),
        "manifest_sha256": hashlib.sha256(out_jsonl.read_bytes()).hexdigest(),
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
