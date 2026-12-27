"""从真实视频构建弱监督 TCN 序列窗口（每帧最佳检测，不做身份连续性）。

仅作补充训练：窗口标签 = 视频级标签；不用于最终 test 指标。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.temporal.appearance import crop_key, extract_appearance_lookup  # noqa: E402
from drone_rescue.temporal.features import build_payload  # noqa: E402
from drone_rescue.temporal.windows import FrameSample, Tracklet, make_windows  # noqa: E402
from drone_rescue.tracking.geometry import Detection  # noqa: E402

VIDEOS = [
    ("data/external/caitou_drowning/videos/drowning_001.mp4", 1),
    ("data/external/caitou_drowning/videos/normal_swim_001.mp4", 0),
    ("data/external/randhana_drowning/videos/drowning.mp4", 1),
    ("data/external/randhana_drowning/videos/drowning_002.mp4", 1),
    ("data/external/randhana_drowning/videos/drowning_005.mp4", 1),
    ("data/external/randhana_drowning/videos/notdrowning.mp4", 0),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="视频弱监督 TCN 序列窗口")
    parser.add_argument("--root", default="../drone-rescue-detection")
    parser.add_argument("--detector", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--sample-fps", type=float, default=8.0)
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--max-windows-per-video", type=int, default=15)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    detector_path = Path(args.detector) if args.detector else (
        root / "weights" / "yolo" / "best_person_v2_ep5.pt"
    )
    out = Path(args.out) if args.out else (
        root / "outputs" / "retrain" / "tcn" / "video_sequence_features.pt"
    )
    frames_dir = root / "outputs" / "retrain" / "video_seq_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    detector = YOLO(str(detector_path))
    windows = []
    summary = {"videos": {}, "windows": 0}
    for rel_path, label in VIDEOS:
        path = root / rel_path
        if not path.exists():
            continue
        stem = f"{path.parent.parent.name}__{path.stem}"
        video_dir = frames_dir / stem
        video_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(fps / args.sample_fps)))
        sequence = []
        frame_index = 0
        batch, indices = [], []

        def flush(batch, indices):
            if not batch:
                return
            results = detector.predict(
                batch, conf=args.conf, imgsz=640, device=args.device, verbose=False
            )
            for frame, index, result in zip(batch, indices, results):
                boxes = result.boxes
                if boxes is None or not len(boxes):
                    continue
                height, width = frame.shape[:2]
                best = None
                for box in boxes:
                    x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                    bbox = (x1 / width, y1 / height, x2 / width, y2 / height)
                    area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
                    score = float(box.conf[0]) * area
                    if best is None or score > best[0]:
                        best = (score, bbox, float(box.conf[0]))
                if best is None:
                    continue
                target = video_dir / f"{index:06d}.jpg"
                if not target.exists():
                    cv2.imwrite(str(target), frame)
                sequence.append((index, best[1], best[2], target))

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % step == 0:
                batch.append(frame)
                indices.append(frame_index)
                if len(batch) >= 16:
                    flush(batch, indices)
                    batch, indices = [], []
            frame_index += 1
        flush(batch, indices)
        cap.release()
        sequence.sort(key=lambda item: item[0])
        if len(sequence) < args.window:
            summary["videos"][path.name] = {"detections": len(sequence), "windows": 0}
            continue
        samples = [
            FrameSample(
                frame_key=f"{stem}:{index}",
                image_path=image,
                bbox=bbox,
                frame_index=index,
                class_id=label,
            )
            for index, bbox, _confidence, image in sequence
        ]
        tracklet = Tracklet(
            track_id=f"{stem}:seq",
            source_group=f"realvideo:{stem}",
            split="train",
            class_id=label,
            samples=samples,
        )
        video_windows = make_windows(tracklet, window=args.window, stride=args.stride)
        if len(video_windows) > args.max_windows_per_video:
            pick = [
                round(i * (len(video_windows) - 1) / (args.max_windows_per_video - 1))
                for i in range(args.max_windows_per_video)
            ]
            video_windows = [video_windows[i] for i in pick]
        windows.extend(video_windows)
        summary["videos"][path.name] = {
            "detections": len(sequence),
            "windows": len(video_windows),
            "label": label,
        }
        print(json.dumps(summary["videos"][path.name], ensure_ascii=False), flush=True)

    if not windows:
        raise RuntimeError("no video sequence windows")
    lookup = extract_appearance_lookup(windows, device="cpu")

    def appearance_provider(window_item, index):
        return lookup[crop_key(window_item.samples[index])]

    payload = build_payload(windows, appearance=appearance_provider)
    for key in ("features", "mask", "frame_y", "lengths", "labels"):
        payload[key] = torch.as_tensor(payload[key])
    payload["groups"] = [item.source_group for item in windows]
    payload["splits"] = [item.split for item in windows]
    payload["track_ids"] = [item.track_id for item in windows]
    payload["window"] = int(args.window)
    summary["windows"] = len(windows)
    summary["label_windows"] = {
        str(k): v for k, v in sorted(Counter(int(v) for v in payload["labels"]).items())
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    (out.parent / "video_sequence_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
