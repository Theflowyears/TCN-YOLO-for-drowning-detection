"""Add verified MOBDrone videos to a person-only YOLO training dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import yaml

_OFFICIAL_TRAIN_PREFIX = "DJI_0915_"
_PUBLISHER_CLIP_ALIASES = {"DJI_0915_0007_40": "DJI_0915_0007_40m"}


def digest(path: Path, algorithm: str) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def build_dataset(source: Path, canonical_yaml: Path, output: Path, stride: int) -> dict:
    if stride < 1:
        raise ValueError("stride must be positive")
    provenance = json.loads((source / "source.json").read_text(encoding="utf-8"))
    if provenance["license"] != "cc-by-4.0" or provenance["doi"] != "10.5281/zenodo.5996890":
        raise ValueError("expected the CC BY 4.0 MOBDrone dataset record")
    annotation_path = source / "annotations_person_coco_classes.json"
    if f"md5:{digest(annotation_path, 'md5')}" != provenance["annotation_md5"]:
        raise ValueError("MOBDrone annotation checksum mismatch")
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    person_id, = [item["id"] for item in annotations["categories"] if item["name"] == "person"]
    boxes = defaultdict(list)
    for annotation in annotations["annotations"]:
        if annotation["category_id"] == person_id and not annotation.get("iscrowd"):
            boxes[annotation["image_id"]].append(annotation["bbox"])
    image_index = defaultdict(dict)
    for image in annotations["images"]:
        clip, index = Path(image["file_name"]).stem.rsplit("_", 1)
        image_index[clip][int(index)] = image
    train_members = [member for member in provenance["members"]
                     if Path(member["member"]).name.startswith(_OFFICIAL_TRAIN_PREFIX)]
    if not train_members:
        raise ValueError("downloaded MOBDrone sample contains no official training clips")

    config = yaml.safe_load(canonical_yaml.read_text(encoding="utf-8"))
    if config["nc"] != 1 or [str(name).lower() for name in config["names"]] != ["person"]:
        raise ValueError("expected a one-class Person dataset")
    base = (canonical_yaml.parent / config.get("path", ".")).resolve()
    config["path"] = base.as_posix()
    training = config["train"] if isinstance(config["train"], list) else [config["train"]]
    config["train"] = [(base / item).resolve(strict=True).as_posix() for item in training]
    for split in ("val", "test"):
        (base / config[split]).resolve(strict=True)

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    image_dir = output / "images" / "mobdrone_train"
    label_dir = output / "labels" / "mobdrone_train"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    counts = {}
    for member in train_members:
        video = source / Path(member["member"]).name
        if digest(video, "sha256") != member["sha256"]:
            raise ValueError(f"video checksum mismatch: {video}")
        annotation_stem = _PUBLISHER_CLIP_ALIASES.get(video.stem, video.stem)
        indexed = image_index[annotation_stem]
        if set(indexed) != set(range(len(indexed))):
            raise ValueError(f"incomplete frame annotations: {video}")
        capture = cv2.VideoCapture(str(video))
        count = frame_index = 0
        try:
            if not capture.isOpened() or not indexed:
                raise ValueError(f"video is unreadable or unannotated: {video}")
            while capture.grab():
                if frame_index % stride == 0:
                    success, frame = capture.retrieve()
                    if not success:
                        raise ValueError(f"cannot decode frame {frame_index} in {video}")
                    image = indexed[frame_index]
                    height, width = frame.shape[:2]
                    if (width, height) != (image["width"], image["height"]):
                        raise ValueError(f"MOBDrone frame has unexpected size: {video} frame {frame_index}")
                    lines = []
                    for x, y, w, h in boxes[image["id"]]:
                        x1, x2 = max(0, x), min(width, x + w)
                        y1, y2 = max(0, y), min(height, y + h)
                        if x2 > x1 and y2 > y1:
                            values = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                                      (x2 - x1) / width, (y2 - y1) / height)
                            lines.append("0 " + " ".join(f"{value:.9g}" for value in values))
                    if lines:
                        stem = f"{video.stem}_{frame_index:06d}"
                        if not cv2.imwrite(str(image_dir / f"{stem}.jpg"), frame):
                            raise OSError(f"could not save MOBDrone training image: {stem}")
                        (label_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                        count += 1
                frame_index += 1
        finally:
            capture.release()
        if frame_index != len(indexed):
            raise ValueError(f"video and annotation frame counts disagree: {video}")
        counts[video.name] = count
    if not sum(counts.values()):
        raise ValueError("no annotated person frames were available")
    config["train"].append(image_dir.as_posix())
    (output / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report = {"source": provenance, "samples_by_video": counts, "stride": stride,
              "official_split": "DJI_0915 train",
              "canonical": canonical_yaml.resolve().as_posix()}
    (output / "build_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.source, args.canonical, args.out, args.stride), indent=2))


if __name__ == "__main__":
    main()
