"""Measure whether a frozen YOLO pose model can supply corroborating evidence."""
from collections import Counter
import json
import sys
from pathlib import Path

import cv2
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from drone_rescue.inference.pose import detect
from scripts.run_joint_video import file_sha256
from drone_rescue.tracking.geometry import iou
from drone_rescue.evaluation.video_alerts import interpolate_box


def inspect(path, stamps, session, counts):
    cap = cv2.VideoCapture(str(path))
    try:
        for t, box, category in stamps:
            cap.set(1, t)
            ok, image = cap.read()
            if not ok:
                raise ValueError("source video missing frame")
            best = max(detect(session, image), default=None, key=lambda pair: iou(pair[0], box))
            counts[category]["samples"] += 1
            if best is None or iou(best[0], box) < .3:
                continue
            counts[category]["localized"] += 1
            visible = best[1][:, 2] >= .4
            if any(visible[wrist] and visible[wrist-4] for wrist in (9, 10)):
                counts[category]["wrist_and_shoulder"] += 1
    finally:
        cap.release()


def main():
    model = ROOT / "weights/pretrained/yolo11n-pose.onnx"
    if file_sha256(model) != "93e2866b0ce678f99b4dd88af0c12e9ea2edf079a361dc2ecbc6226b77ff6408":
        raise ValueError("unexpected model digest")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])
    out = ROOT / "outputs/joint"
    data = json.loads((out / "coop_live.json").read_text())
    counts = {}
    for split, rows in data["video_traces"].items():
        for row in rows:
            if not row["events"]:
                continue
            category = split + ":" + row["group"]
            counts.setdefault(category, Counter())
            stamps = [(row["start_frame"] + t, interpolate_box(target, t), category)
                      for (a, b), target in zip(row["events"], row["event_targets"], strict=True)
                      for t in range(a, b, round(row["fps"] / 3))]
            inspect(Path(row["video"]), stamps, session, counts)
    for row in json.loads((out / "coop_fresh.json").read_text())["records"]:
        category = "new_false_alert:" + row["source"]["file"]
        counts.setdefault(category, Counter())
        boxes = {(t, key): b for t, key, b in row["trace"]["boxes"]}
        start = round(row["trace"]["fps"] * row["segment"][0])
        stamps = [(a["frame_index"] + start, boxes[a["frame_index"], a["track_id"]], category)
                  for a in row["alerts"]]
        inspect(ROOT / "data/external/dvids_water_rescue" / row["source"]["file"], stamps, session, counts)
    (out / "coop_pose.json").write_text(json.dumps(counts, indent=2))
    print(counts)


if __name__ == "__main__":
    main()
