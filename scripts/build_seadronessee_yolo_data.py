"""Add SeaDronesSee swimmer images to a separate three-class training dataset."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.data.manifest import parse_label_file  # noqa: E402
from drone_rescue.data.seadronessee import read_swimmer_class, require_license_record  # noqa: E402
from drone_rescue.data.seadronessee_source import IMAGE_SUFFIXES  # noqa: E402


def build_dataset(canonical_yaml: Path, source: Path, output: Path, licenses: Path) -> dict:
    license_record = require_license_record(licenses, "SeaDronesSee")
    swimmer_id = read_swimmer_class(source / "data" / "data.yaml")
    config = yaml.safe_load(canonical_yaml.read_text(encoding="utf-8"))
    if config["names"] != ["Swimming", "Drowning", "Person out of water"]:
        raise ValueError("expected canonical class order Swimming, Drowning, Person out of water")

    base = (canonical_yaml.parent / config.get("path", ".")).resolve()
    splits = {}
    for split in ("train", "val", "test"):
        entries = config[split] if isinstance(config[split], list) else [config[split]]
        paths = [(base / entry).resolve(strict=True).as_posix() for entry in entries]
        splits[split] = paths if isinstance(config[split], list) else paths[0]

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    train_images = output / "images" / "seadronessee_train"
    train_labels = output / "labels" / "seadronessee_train"
    train_images.mkdir(parents=True)
    train_labels.mkdir(parents=True)
    counts = {}
    source_data = source / "data"
    for shard in sorted((source_data / "images" / "train").iterdir()):
        if not shard.is_dir():
            continue
        images = 0
        for path in sorted(shard.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            detections = parse_label_file(
                source_data / "labels" / "train" / shard.name / f"{path.stem}.txt",
                num_classes=swimmer_id + 1,
            )
            labels = []
            for det in detections:
                if det.class_id == swimmer_id:
                    x1, y1, x2, y2 = det.bbox
                    coords = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
                    labels.append("0 " + " ".join(f"{value:.9g}" for value in coords))
            if labels:
                name = f"{shard.name}_{path.stem}"
                os.link(path, train_images / f"{name}{path.suffix.lower()}")
                (train_labels / f"{name}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
                images += 1
        counts[shard.name] = images
    if not sum(counts.values()):
        raise ValueError("SeaDronesSee contains no paired swimmer images")

    if isinstance(splits["train"], str):
        splits["train"] = [splits["train"]]
    splits["train"].append(train_images.as_posix())
    data_yaml = output / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({**config, "path": base.as_posix(), **splits},
                                        sort_keys=False), encoding="utf-8")
    report = {"data": data_yaml.as_posix(), "swimmer_images": counts,
              "source": license_record, "canonical": str(canonical_yaml.resolve())}
    (output / "build_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                               encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--licenses", type=Path, default=ROOT / "data/manifests/source_licenses.jsonl")
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.canonical, args.source, args.out, args.licenses),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
