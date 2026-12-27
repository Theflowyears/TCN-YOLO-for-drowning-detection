"""从真实泳池视频构建 1288 维 TCN 窗口（弱视频级标签）。

显式视频登记：只使用标签明确的 drowning/normal 视频；`both2.mp4`、`test.mp4`
因标签不明确被明确跳过（不再静默丢弃）。窗口标签 = 视频级标签，仅作补充训练；
最终评估仍用 DST1005 的标注窗口 test split。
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
from drone_rescue.tracking.tracker import TrackManager  # noqa: E402

VIDEOS = [
    ("data/external/caitou_drowning/videos/drowning_001.mp4", 1),
    ("data/external/caitou_drowning/videos/normal_swim_001.mp4", 0),
    ("data/external/randhana_drowning/videos/drowning.mp4", 1),
    ("data/external/randhana_drowning/videos/drowning_001.mp4", 1),
    ("data/external/randhana_drowning/videos/drowning_002.mp4", 1),
    ("data/external/randhana_drowning/videos/drowning_005.mp4", 1),
    ("data/external/randhana_drowning/videos/drowning_005_1.mp4", 1),
    ("data/external/randhana_drowning/videos/drowning_006_2.mp4", 1),
    ("data/external/randhana_drowning/videos/drowning_006_3.mp4", 1),
    ("data/external/randhana_drowning/videos/drowning_1.mp4", 1),
    ("data/external/randhana_drowning/videos/drowning__006_1.mp4", 1),
    ("data/external/randhana_drowning/videos/notdrowning.mp4", 0),
]
SKIPPED_VIDEOS = {
    "both2.mp4": "mixed/ambiguous label",
    "test.mp4": "no explicit label",
}


def build_video_windows(
    root: Path,
    detector_path: Path,
    window: int = 16,
    stride: int = 8,
    sample_fps: float = 5.0,
    conf: float = 0.25,
    min_frames: int = 4,
    device: str = "0",
    frames_dir: Path | None = None,
):
    detector = YOLO(str(detector_path))
    frames_dir = frames_dir or (root / "outputs" / "retrain" / "video_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    windows = []
    summary = {"videos": {}, "skipped": SKIPPED_VIDEOS, "windows": 0}
    for rel_path, label in VIDEOS:
        path = root / rel_path
        if not path.exists():
            summary["videos"][path.name] = {"status": "missing"}
            continue
        stem = f"{path.parent.parent.name}__{path.stem}"
        video_frames_dir = frames_dir / stem
        video_frames_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            summary["videos"][path.name] = {"status": "unreadable"}
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(fps / sample_fps)))
        max_age = max(3, 2 * step)
        manager = TrackManager(max_age=max_age, min_hits=1, gate=0.15, id_prefix=f"{stem}:")
        frame_paths: dict[int, Path] = {}
        frame_index = 0
        batch_frames = []
        batch_indices = []
        detected_frames = 0

        def flush(batch, indices):
            nonlocal detected_frames
            if not batch:
                return
            results = detector.predict(
                batch, conf=conf, imgsz=640, device=device, verbose=False
            )
            for frame, index, result in zip(batch, indices, results):
                boxes = result.boxes
                detections = []
                if boxes is not None and len(boxes):
                    height, width = frame.shape[:2]
                    for box in boxes:
                        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                        detections.append(
                            Detection(
                                0,
                                (x1 / width, y1 / height, x2 / width, y2 / height),
                                float(box.conf[0]),
                            )
                        )
                if detections:
                    target = video_frames_dir / f"{index:06d}.jpg"
                    if not target.exists():
                        cv2.imwrite(str(target), frame)
                    frame_paths[index] = target
                    detected_frames += 1
                manager.update(detections, index)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % step == 0:
                batch_frames.append(frame)
                batch_indices.append(frame_index)
                if len(batch_frames) >= 16:
                    flush(batch_frames, batch_indices)
                    batch_frames, batch_indices = [], []
            frame_index += 1
        flush(batch_frames, batch_indices)
        cap.release()

        tracks = [*manager.finished_tracks(), *manager.active_tracks()]
        video_windows = 0
        for track in tracks:
            if len(track.samples) < min_frames:
                continue
            samples = []
            for observation in track.samples:
                image_path = frame_paths.get(observation.frame_index)
                if image_path is None:
                    continue
                samples.append(
                    FrameSample(
                        frame_key=f"{stem}:{observation.frame_index}",
                        image_path=image_path,
                        bbox=observation.bbox,
                        frame_index=observation.frame_index,
                        class_id=label,
                    )
                )
            if len(samples) < min_frames:
                continue
            tracklet = Tracklet(
                track_id=track.track_id,
                source_group=f"realvideo:{stem}",
                split="train",
                class_id=label,
                samples=samples,
            )
            for item in make_windows(tracklet, window=window, stride=stride):
                windows.append(item)
                video_windows += 1
        summary["videos"][path.name] = {
            "label": label,
            "fps": fps,
            "sample_step": step,
            "detected_frames": detected_frames,
            "tracks": len(tracks),
            "windows": video_windows,
        }
        print(json.dumps(summary["videos"][path.name], ensure_ascii=False), flush=True)

    if not windows:
        raise RuntimeError("no video windows")
    lookup = extract_appearance_lookup(windows, device=device)

    def appearance_provider(window_item, index):
        return lookup[crop_key(window_item.samples[index])]

    payload = build_payload(windows, appearance=appearance_provider)
    payload["features"] = torch.as_tensor(payload["features"])
    payload["mask"] = torch.as_tensor(payload["mask"])
    payload["frame_y"] = torch.as_tensor(payload["frame_y"])
    payload["lengths"] = torch.as_tensor(payload["lengths"])
    payload["labels"] = torch.as_tensor(payload["labels"])
    payload["groups"] = [item.source_group for item in windows]
    payload["splits"] = [item.split for item in windows]
    payload["track_ids"] = [item.track_id for item in windows]
    payload["window"] = int(window)
    summary["windows"] = len(windows)
    summary["label_windows"] = {
        str(key): value
        for key, value in sorted(Counter(int(value) for value in payload["labels"]).items())
    }
    return payload, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="从真实视频构建 1288 维 TCN 数据")
    parser.add_argument("--root", default="../drone-rescue-detection")
    parser.add_argument("--detector", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    detector = Path(args.detector) if args.detector else (
        root / "weights" / "yolo" / "best_person_v2.pt"
    )
    out = Path(args.out) if args.out else (
        root / "outputs" / "retrain" / "tcn" / "video_features.pt"
    )
    payload, summary = build_video_windows(
        root, detector, window=args.window, stride=args.stride,
        sample_fps=args.sample_fps, conf=args.conf, device=args.device,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    (out.parent / "video_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
