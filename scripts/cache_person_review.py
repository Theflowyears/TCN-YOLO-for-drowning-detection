"""Run a separate general-purpose YOLO on frames with a scored maritime track."""
import argparse
import json
from itertools import batched
from pathlib import Path
import sys

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from drone_rescue.inference.joint import predict_detections
from scripts.run_joint_video import file_sha256, read_manifest


def frames(entry, indices):
    cap = cv2.VideoCapture(str(entry["video"]))
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, entry["start_frame"]):
            raise ValueError("cannot seek")
        for t in range(max(indices, default=-1) + 1):
            if not cap.grab():
                raise ValueError("unexpected end of video")
            if t in indices:
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError("cannot decode")
                yield t, image
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "weights", "cache", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    model = YOLO(str(args.weights))
    if model.names.get(0) != "person":
        raise ValueError("expected COCO person as class zero")
    payload = dict(weights=file_sha256(args.weights), manifest=file_sha256(args.manifest), rows=[])
    for i, entry in enumerate(read_manifest(args.manifest)):
        cache = torch.load(args.cache / f"{i:03}.pt", weights_only=True)
        if cache["manifest"] != payload["manifest"] or cache["video_sha256"] != entry["video_sha256"]:
            raise ValueError("wrong source for review")
        indices = {e[0] for e in cache["evidence"]}
        observations = {}
        for batch in batched(frames(entry, indices), 6):
            ids, images = zip(*batch)
            outputs = predict_detections(model, list(images), confidence=.05, imgsz=960, device=args.device)
            for t, detections in zip(ids, outputs, strict=True):
                observations[t] = [(d.bbox, d.confidence) for d in detections if d.class_id == 0]
        payload["rows"].append(observations)
        print(i, len(indices), sum(bool(o) for o in observations.values()), flush=True)
    args.out.write_text(json.dumps(payload))


if __name__ == "__main__":
    main()
