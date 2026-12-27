"""Build detection images and unlabeled motion windows from publisher training videos."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone_rescue.temporal.kinematics import kinematic_features
from drone_rescue.temporal.motion import MOTION_PROFILE, motion_descriptor, motion_patch

DATA = ROOT / "data/external/mobdrone_video_expanded"
OUT = ROOT / "outputs/joint/maritime_pretraining"


def process(member, frames, annotations):
    stem = Path(member["member"]).stem
    source = DATA / f"{stem}.mp4"
    with source.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != member["sha256"]:
            raise ValueError(f"video checksum mismatch: {source}")
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    assert capture.isOpened() and fps > 0, source
    tracks = defaultdict(list)
    images = []
    # Retain many small objects at their original scale and include annotated-empty
    # scenes. Repeated image crops are not counted as independent input frames.
    image_step = 5
    motion_step = max(1, round(fps / 15))
    grid = sorted(frames)
    first, last = grid[0], grid[-1]
    assert first == 0 and len(frames) == last + 1
    try:
        for index in range(last + 1):
            assert capture.grab(), (stem, index)
            if index % image_step and index % motion_step:
                continue
            width, height, frame_id = frames[index]
            boxes = annotations.get(frame_id, ())
            if index % image_step and not boxes:
                continue
            ok, image = capture.retrieve()
            assert ok and image.shape[:2] == (height, width), (stem, index)
            pixels = []
            for track, box in boxes:
                x, y, w, h = box
                x1, y1, x2, y2 = max(x / width, 0), max(y / height, 0), min((x + w) / width, 1), min((y + h) / height, 1)
                if x2 <= x1 or y2 <= y1:
                    continue
                normalized = (x1, y1, x2, y2)
                if track is not None and index % motion_step == 0:
                    patch = motion_patch(image, normalized)
                    if patch is not None:
                        tracks[track].append((index, normalized, patch))
                pixels.append(normalized)
            if index % image_step == 0:
                name = f"{stem}_{index:06d}"
                dst = OUT / "images/train" / f"{name}.jpg"
                if not dst.exists():
                    assert cv2.imwrite(str(dst), image, [cv2.IMWRITE_JPEG_QUALITY, 86]), dst
                yolo = (( (a+c)/2, (b+d)/2, c-a, d-b) for a,b,c,d in pixels)
                rows = ["0 " + " ".join(f"{value:.8f}" for value in row) for row in yolo]
                (OUT / "labels/train" / f"{name}.txt").write_text("\n".join(rows), encoding="ascii")
                images.append(dst.as_posix())
    finally:
        capture.release()
    windows = []
    for track in tracks.values():
        features = []
        past = None
        times = [index * 30 / fps for index, _, _ in track]
        motion = kinematic_features([b for _, b, _ in track], times)
        for j, ((_, _, patch), kin) in enumerate(zip(track, motion, strict=True)):
            delta = 3 if j == 0 else times[j] - times[j - 1]
            if delta > 6:
                features = []
                past = None
            features.append(np.concatenate((motion_descriptor(patch, past, delta), kin)))
            past = patch
            if len(features) == 16:
                windows.append(np.stack(features))
                features = features[8:]
    print(stem, len(images), len(windows), flush=True)
    return stem, images, windows


def main():
    cv2.setNumThreads(1)
    for folder in ("images/train", "labels/train"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DATA / "source.json").read_text())
    with (DATA / "annotations_person_coco_classes.json").open("rb") as stream:
        assert manifest["annotation_md5"] == "md5:" + file_digest(stream, "md5").hexdigest()
    coco = json.loads((DATA / "annotations_person_coco_classes.json").read_text())
    category = next(row["id"] for row in coco["categories"] if row["name"] == "person")
    annotations = defaultdict(list)
    for row in coco["annotations"]:
        if row["category_id"] == category and not row.get("iscrowd"):
            annotations[row["image_id"]].append((row.get("attributes", {}).get("track_id"), row["bbox"]))
    clips = defaultdict(dict)
    for row in coco["images"]:
        name, index = Path(row["file_name"]).stem.rsplit("_", 1)
        if name.startswith("DJI_0915_"):
            source_name = {"DJI_0915_0007_40m": "DJI_0915_0007_40"}.get(name, name)
            clips[source_name][int(index)] = (row["width"], row["height"], row["id"])
    members = manifest["members"]
    assert len(members) == 40 and set(clips) == {Path(m["member"]).stem for m in members}
    with ThreadPoolExecutor(4) as workers:
        results = list(workers.map(lambda m: process(m, clips[Path(m["member"]).stem], annotations), members))
    images = sorted(path for _, paths, _ in results for path in paths)
    windows = [w for _, _, seq in results for w in seq]
    groups = [name for name, _, seq in results for _ in seq]
    assert len(images) == len(set(images)) and len(images) >= 13615
    frame_list = OUT / "train.txt"
    frame_list.write_text("\n".join(images) + "\n", encoding="utf-8")
    val = ROOT / "outputs/joint/person_clean_mirror/images/val_clean"
    (OUT / "data.yaml").write_text(yaml.safe_dump({"train": frame_list.as_posix(), "val": val.as_posix(),
                                                 "names": ["Person"]}, sort_keys=False))
    torch.save({"features": torch.from_numpy(np.stack(windows)), "clips": groups,
                "feature_profile": MOTION_PROFILE, "source_groups": ["mobdrone:official_training"]},
               OUT / "unlabeled_motion.pt")
    details = {"dataset": manifest["doi"], "recording_group": "DJI_0915", "source_videos": len(results),
               "distinct_detection_frames": len(images), "unlabeled_motion_windows": len(windows),
               "per_video": [{"video": name, "detection_frames": len(items), "motion_windows": len(seq)}
                             for name, items, seq in results]}
    (OUT / "source_summary.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(len(images), len(windows), flush=True)


if __name__ == "__main__":
    main()
