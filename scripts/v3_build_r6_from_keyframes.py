"""Convert exported human sparse keyframes (keyframes_r6.json) into:
  1. Canonical (16, 32) TCN motion windows + 16-frame metadata compatible with v3_build_supervised_dataset.py
  2. Real-world drowning YOLO fine-tuning frames & labels (yolo_drowning_patch/)

Strictly enforces zero holdout overlap. Does NOT modify configs/dual_v2.json, default weights,
or R1-R5 datasets, and does NOT start training.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from scripts.historical_holdouts import identity, protection
from scripts.train_video_clip_head import load_blocked_groups
from v3_pair import features, motion_patch

ACQ = ROOT / "outputs/experiments/dual_v3/acquisition/user_drowning_20261224"
PT_OUT = ROOT / "outputs/experiments/dual_v3/pretraining/user_drowning_20261224_human"
SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
OUT = SUP / "round6_user"
YOLO_OUT = OUT / "yolo_drowning_patch"
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"

VALID_ROLES = {"distress_pos", "normal_swim_neg", "rescuer_neg"}


def _clamp_box(box: list[float]) -> list[float]:
    x1, y1, x2, y2 = (float(v) for v in box)
    x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
    y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
    return [x1, y1, x2, y2]


def interpolate_track_boxes(
    keyframes: list[dict],
    fps: float,
    step: int,
    max_frame: int | None = None,
) -> list[tuple[int, float, list[float]]]:
    """Sort keyframes by time and linearly interpolate boxes on exact 10 Hz clock (fi = k * step)."""
    if not keyframes or fps <= 0 or step <= 0:
        return []
    kfs = sorted(
        ({"t": float(k["t"]), "box": _clamp_box(k["box"])} for k in keyframes if len(k.get("box", ())) == 4),
        key=lambda k: k["t"],
    )
    if not kfs:
        return []
    if len(kfs) == 1:
        fi = max(0, int(round(kfs[0]["t"] * fps / step)) * step)
        if max_frame is not None and fi > max_frame:
            fi = (max_frame // step) * step
        return [(fi, fi / fps, kfs[0]["box"])]

    t_min = kfs[0]["t"]
    t_max = kfs[-1]["t"]
    dt = step / fps
    k_start = max(0, int(np.ceil((t_min - 1e-6) / dt)))
    k_end = int(np.floor((t_max + 1e-6) / dt))
    if max_frame is not None:
        k_end = min(k_end, max_frame // step)
    if k_end < k_start:
        return []

    out: list[tuple[int, float, list[float]]] = []
    ki = 0
    for k in range(k_start, k_end + 1):
        fi = k * step
        ts = fi / fps
        while ki + 1 < len(kfs) and kfs[ki + 1]["t"] < ts - 1e-9:
            ki += 1
        if ki + 1 >= len(kfs):
            box = list(kfs[-1]["box"])
        else:
            a, b = kfs[ki], kfs[ki + 1]
            if b["t"] <= a["t"] + 1e-9:
                box = list(b["box"])
            else:
                u = float(np.clip((ts - a["t"]) / (b["t"] - a["t"]), 0.0, 1.0))
                box = _clamp_box([a["box"][j] + u * (b["box"][j] - a["box"][j]) for j in range(4)])
        if box[2] - box[0] > 1e-4 and box[3] - box[1] > 1e-4:
            out.append((fi, ts, box))
    return out


def decode_frames(video_path: str | Path, needed: list[int]) -> dict[int, np.ndarray]:
    decoded: dict[int, np.ndarray] = {}
    if not needed:
        return decoded
    cap = cv2.VideoCapture(str(video_path))
    try:
        last = -1
        for fi in sorted(set(int(f) for f in needed)):
            if last < 0 or fi - last > 60:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            else:
                for _ in range(last + 1, fi):
                    cap.grab()
            ok, frame = cap.read()
            if ok and frame is not None:
                decoded[fi] = frame
            last = fi
    finally:
        cap.release()
    return decoded


def build_windows_from_dense_track(
    video_path: str | Path,
    dense_points: list[tuple[int, float, list[float]]],
    track_num: int,
    stride: int = 8,
    decoded: dict[int, np.ndarray] | None = None,
) -> list[dict]:
    """Build canonical (16, 32) TCN windows with stride-8 sliding from dense 10 Hz track boxes."""
    if len(dense_points) < 16:
        return []
    frames_needed = [int(p[0]) for p in dense_points]
    if decoded is None:
        decoded = decode_frames(video_path, frames_needed)

    valid_seq: list[tuple[int, tuple[float, float, float, float], np.ndarray, float]] = []
    for fi, ts, box in dense_points:
        im = decoded.get(int(fi))
        if im is None:
            continue
        b_tup = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        patch = motion_patch(im, b_tup)
        if patch is None:
            continue
        valid_seq.append((int(fi), b_tup, patch, float(ts)))

    windows: list[dict] = []
    if len(valid_seq) < 16:
        return windows

    for start in range(0, len(valid_seq) - 16 + 1, stride):
        chunk = valid_seq[start : start + 16]
        f_idxs, boxes, patches, stamps = zip(*chunk)
        x, m = features(list(zip(stamps, boxes, patches)))
        if not m.all() or not torch.isfinite(x).all():
            continue
        med_h = float(np.median([b[3] - b[1] for b in boxes]))
        windows.append({
            "track": int(track_num),
            "frames": [int(f) for f in f_idxs],
            "boxes": [[float(v) for v in b] for b in boxes],
            "times": [float(t) for t in stamps],
            "x": x.detach().cpu().float(),
            "view": "surface" if med_h >= 0.05 else "aerial",
        })
    return windows


def export_yolo_patch(
    decoded_frames: dict[int, np.ndarray],
    tracks_dense: dict[str, dict[int, list[float]]],
    keyframe_frames: set[int],
    out_dir: Path,
    stem: str,
    fps: float,
    sample_interval_s: float = 0.5,
) -> dict:
    """Save sampled frames + merged YOLO labels (all concurrent annotated tracks per frame)."""
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    by_frame: dict[int, list[list[float]]] = {}
    for _, f_map in tracks_dense.items():
        for fi, box in f_map.items():
            by_frame.setdefault(int(fi), []).append(box)

    if not by_frame:
        return {"images": 0, "boxes": 0}

    min_gap = max(1, int(round(sample_interval_s * fps)))
    selected: list[int] = []
    last_f = -min_gap * 2
    for fi in sorted(by_frame):
        if fi in keyframe_frames or (fi - last_f >= min_gap):
            if fi in decoded_frames:
                selected.append(fi)
                last_f = fi

    n_imgs = 0
    n_boxes = 0
    for fi in selected:
        boxes = by_frame[fi]
        lines = []
        for box in boxes:
            x1, y1, x2, y2 = _clamp_box(box)
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1e-4 or bh <= 1e-4:
                continue
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        if not lines:
            continue
        name = f"{stem}_f{fi:06d}"
        cv2.imwrite(str(img_dir / f"{name}.jpg"), decoded_frames[fi], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        (lbl_dir / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        n_imgs += 1
        n_boxes += len(lines)

    return {"images": n_imgs, "boxes": n_boxes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keyframes", type=Path, required=True, help="Exported keyframes_r6.json path")
    parser.add_argument("--stride", type=int, default=8)
    args = parser.parse_args()

    kf_data = json.loads(args.keyframes.read_text(encoding="utf-8"))
    if kf_data.get("schema_version") != "r6_keyframes_v1":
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
            role = tr.get("role", "distress_pos")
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
            role = tr.get("role", "distress_pos")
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
                wid = f"r6h_{stem}_{tid}_f{w['frames'][0]}"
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
                    "annotation_source": "human_keyframe_r6",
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
                        "detector": "human_keyframe_r6",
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
        }
        print(f"[{stem}] tracks={len(dense_by_track)} tcn_windows={len(v_rows)} yolo_imgs={y_stat['images']} yolo_boxes={y_stat['boxes']}", flush=True)

    with (OUT / "human_keyframe_windows.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    (OUT / "decisions_r6_human.json").write_text(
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
        "schema_version": "r6_human_build_v1",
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
