"""Convert exported human sparse keyframes (keyframes_r8.json) into:
  1. Canonical (16, 32) TCN motion windows + 16-frame metadata compatible with v3_build_supervised_dataset.py
  2. Real-world outdoor normal-swim/diving YOLO fine-tuning frames & labels (round8_user/yolo_drowning_patch/)

Strictly enforces zero holdout overlap. Does NOT modify configs/dual_v2.json, default weights,
or R1-R7 datasets, and does NOT start training.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from scripts.historical_holdouts import identity, protection
from scripts.train_video_clip_head import load_blocked_groups
from v3_build_r6_from_keyframes import (
    VALID_ROLES,
    build_windows_from_dense_track,
    decode_frames,
    export_yolo_patch,
    interpolate_track_boxes,
)

ACQ = ROOT / "outputs/experiments/dual_v3/acquisition/user_normal_20261225"
PT_OUT = ROOT / "outputs/experiments/dual_v3/pretraining/user_normal_20261225_human"
SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
OUT = SUP / "round8_user"
YOLO_OUT = OUT / "yolo_drowning_patch"
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keyframes", type=Path, required=True, help="Exported keyframes_r8.json path")
    parser.add_argument("--stride", type=int, default=8)
    args = parser.parse_args()

    kf_data = json.loads(args.keyframes.read_text(encoding="utf-8"))
    if kf_data.get("schema_version") != "r8_keyframes_v1":
        raise ValueError(f"Unexpected schema_version: {kf_data.get('schema_version')}")

    manifest = {m["stem"]: m for m in json.loads((ACQ / "manifest.json").read_text(encoding="utf-8"))}

    # Strict holdout protection
    prot = protection(ROOT / "outputs/joint", [])["blocked"]
    blk_g = set(load_blocked_groups()) | set(prot["group"])
    diag_shas = {
        json.loads(l)["video_sha256"].lower()
        for l in (CAT / "val_video_diagnostic.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l).get("video_sha256")
    }
    blk_h = {h.lower() for h in prot["hash"]} | diag_shas

    PT_OUT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    decisions: dict[str, str] = {}
    yolo_totals = {"images": 0, "boxes": 0}
    per_video: dict[str, dict] = {}
    role_counts: Counter[str] = Counter()
    view_counts: Counter[str] = Counter()

    for stem, v_entry in sorted(kf_data.get("videos", {}).items()):
        tracks = v_entry.get("tracks") or []
        if not tracks:
            continue
        if stem not in manifest:
            raise ValueError(f"Unknown video stem in keyframes JSON: {stem}")
        row = manifest[stem]
        if row["sha256"].lower() in blk_h or identity(row["source_group"]) in blk_g:
            raise ValueError(f"Holdout overlap blocked for {stem}")
        if v_entry.get("sha256") and v_entry["sha256"].lower() != row["sha256"].lower():
            raise ValueError(f"SHA mismatch for {stem}: JSON {v_entry['sha256']} != manifest {row['sha256']}")

        cap = cv2.VideoCapture(row["path"])
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            cap.release()
        if not (5.0 <= fps <= 120.0):
            fps = 30.0
        step = max(1, round(fps / 10.0))
        max_frame = max(0, nf - 1) if nf > 0 else None

        dense_by_track: dict[str, list[tuple[int, float, list[float]]]] = {}
        dense_map: dict[str, dict[int, list[float]]] = {}
        kf_frames: set[int] = set()
        needed: set[int] = set()

        for t_idx, tr in enumerate(tracks, start=1):
            role = tr.get("role", row.get("default_role", "normal_swim_neg"))
            if role not in VALID_ROLES:
                raise ValueError(f"Invalid role '{role}' on {stem}/{tr.get('id')}")
            kfs = tr.get("keyframes") or []
            if not kfs:
                continue
            tid = str(tr.get("id") or f"T{t_idx}")
            dense = interpolate_track_boxes(kfs, fps=fps, step=step, max_frame=max_frame)
            if not dense:
                continue
            dense_by_track[tid] = dense
            dense_map[tid] = {fi: box for fi, _, box in dense}
            for fi, _, _ in dense:
                needed.add(fi)
            for k in kfs:
                fi = max(0, int(round(float(k["t"]) * fps / step)) * step)
                if max_frame is not None:
                    fi = min(fi, (max_frame // step) * step)
                kf_frames.add(fi)
                needed.add(fi)

        decoded = decode_frames(row["path"], sorted(needed))
        pt_windows: list[dict] = []
        v_rows: list[dict] = []

        for t_idx, tr in enumerate(tracks, start=1):
            tid = str(tr.get("id") or f"T{t_idx}")
            if tid not in dense_by_track:
                continue
            role = tr.get("role", row.get("default_role", "normal_swim_neg"))
            wins = build_windows_from_dense_track(
                row["path"],
                dense_by_track[tid],
                track_num=t_idx,
                stride=args.stride,
                decoded=decoded,
            )
            for w in wins:
                win_idx = len(pt_windows)
                pt_windows.append(w)
                wid = f"r8h_{stem}_{tid}_f{w['frames'][0]}"
                rec = {
                    "window_id": wid,
                    "stem": stem,
                    "sha256": row["sha256"],
                    "video_path": row["path"],
                    "pt_cache": str((PT_OUT / f"{stem}.pt").relative_to(ROOT).as_posix()),
                    "win_idx_in_pt": win_idx,
                    "canonical_group": row["source_group"],
                    "title": row["original_name"],
                    "view": w["view"],
                    "track": int(t_idx),
                    "track_label": tid,
                    "frames": w["frames"],
                    "boxes": w["boxes"],
                    "t_start": round(float(w["times"][0]), 2),
                    "t_end": round(float(w["times"][-1]), 2),
                    "passed_checks": True,
                    "tier": "A",
                    "role": f"human_{role}",
                    "annotation_source": "human_keyframe_r8",
                    "blind": False,
                }
                v_rows.append(rec)
                decisions[wid] = role
                role_counts[role] += 1
                view_counts[w["view"]] += 1

        if pt_windows:
            torch.save(
                {
                    "key": {
                        "source": row["sha256"],
                        "detector": "human_keyframe_r8",
                        "tracker": "linear_interp_10hz",
                    },
                    "diagnostic_only": False,
                    "windows": pt_windows,
                },
                PT_OUT / f"{stem}.pt",
            )

        y_stat = export_yolo_patch(decoded, dense_map, kf_frames, YOLO_OUT, stem, fps=fps)
        yolo_totals["images"] += y_stat["images"]
        yolo_totals["boxes"] += y_stat["boxes"]
        all_rows.extend(v_rows)
        per_video[stem] = {
            "tracks": len(dense_by_track),
            "tcn_windows": len(v_rows),
            "yolo_images": y_stat["images"],
            "yolo_boxes": y_stat["boxes"],
            "fps": round(fps, 3),
        }
        print(
            f"[{stem}] tracks={len(dense_by_track)} tcn_windows={len(v_rows)} "
            f"yolo_imgs={y_stat['images']} yolo_boxes={y_stat['boxes']} fps={fps:.2f}",
            flush=True,
        )

    with (OUT / "human_keyframe_windows.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    (OUT / "decisions_r8_human.json").write_text(
        json.dumps({"decisions": decisions, "source_keyframes": str(args.keyframes.resolve())}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    YOLO_OUT.mkdir(parents=True, exist_ok=True)
    (YOLO_OUT / "patch_summary.json").write_text(
        json.dumps({"total_images": yolo_totals["images"], "total_boxes": yolo_totals["boxes"], "per_video": per_video}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    summary = {
        "schema_version": "r8_human_build_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_keyframes": str(args.keyframes.resolve()),
        "videos_with_annotations": len(per_video),
        "total_tcn_windows": len(all_rows),
        "by_role": dict(role_counts),
        "by_view": dict(view_counts),
        "yolo_patch": yolo_totals,
        "holdout_overlap": 0,
        "per_video": per_video,
    }
    (OUT / "human_build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
