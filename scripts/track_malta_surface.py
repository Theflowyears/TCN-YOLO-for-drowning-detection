"""Track clean CC BY 4.0 Malta surface swimming clips with single-pass YOLO + TrackManager."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from drone_rescue.inference.joint import predict_detections
from drone_rescue.tracking.tracker import TrackManager
from scripts.auto_annotate_tracks import sample_anchors

DEFAULT_CLIPS = (
    "01-DIVE_P001_FLY_SIDE_20250415_020_SWIM2.MP4",
    "02-DIVE_P001_BACK_SIDE_20250415_010_SWIM2.MP4",
    "03-DIVE_P001_FREE_SIDE_20250415_008_SWIM2.MP4",
    "04-DIVE_P001_BREAST_SIDE_20250415_024_SWIM2.MP4",
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/external/malta_swimming_sample")
    p.add_argument("--detector", type=Path, default=ROOT / "outputs/experiments/joint_1215/yolo11s_v2/detector/weights/best.pt")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/experiments/joint_1216/malta_surface_tracks.json")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--min-anchors", type=int, default=8)
    args = p.parse_args()

    meta_src = json.loads((args.data_dir / "source.json").read_text(encoding="utf-8"))
    by_file = {row["file"]: row for row in meta_src.get("samples", [])}

    from ultralytics import YOLO
    model = YOLO(str(args.detector))
    tracks_out = []

    for fname in DEFAULT_CLIPS:
        row = by_file[fname]
        vid_path = args.data_dir / fname
        with vid_path.open("rb") as f:
            digest = file_digest(f, "sha256").hexdigest()
        if digest != row["sha256"]:
            raise ValueError(f"sha256 mismatch on {vid_path}: {digest} != {row['sha256']}")

        cap = cv2.VideoCapture(str(vid_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0 or total < 1:
            cap.release()
            raise ValueError(f"unreadable video {vid_path}")

        interval = max(1.0, fps / 10.0)
        max_age = min(14, max(2, math.floor(0.4 * fps)))
        manager = TrackManager(max_age=max_age, min_hits=1, max_area_ratio=3.0)
        obs_by_track: dict[int, list[dict]] = {}
        frame_idx = 0
        next_idx = 0.0
        try:
            while frame_idx < total:
                if not cap.grab():
                    break
                if frame_idx < round(next_idx):
                    frame_idx += 1
                    continue
                next_idx += interval
                ok, frame = cap.retrieve()
                if not ok:
                    frame_idx += 1
                    continue
                dets = predict_detections(model, [frame], confidence=0.12, imgsz=args.imgsz, device=args.device)[0]
                strong = [d for d in dets if d.confidence >= 0.25]
                weak = tuple(d for d in dets if d.confidence < 0.25)
                active_tracks = manager.update(strong, frame_idx, low_confidence=weak)
                for tr in active_tracks:
                    if tr.last_index == frame_idx:
                        obs_by_track.setdefault(tr.track_id, []).append({
                            "time": frame_idx / fps,
                            "box": tr.bbox,
                        })
                frame_idx += 1
        finally:
            cap.release()

        kept_for_vid = 0
        for obs in obs_by_track.values():
            anchors = sample_anchors(obs, step_sec=0.25)
            if len(anchors) < args.min_anchors:
                continue
            tracks_out.append({
                "path": str(vid_path.resolve()),
                "sha256": digest,
                "source": row.get("member", fname),
                "license": meta_src.get("license", "CC BY 4.0"),
                "group": f"malta_surface:{vid_path.stem}",
                "video": vid_path.stem,
                "split": "train",
                "role": "control_swim",
                "label": 0,
                "view": "surface",
                "reviewed": False,
                "audit_tier": "auto_high_conf",
                "anchors": anchors,
            })
            kept_for_vid += 1
        print(f"{fname}: tracks={kept_for_vid}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tracks_out, indent=2), encoding="utf-8")
    print(f"Wrote {len(tracks_out)} malta surface tracks -> {args.out}")


if __name__ == "__main__":
    main()
