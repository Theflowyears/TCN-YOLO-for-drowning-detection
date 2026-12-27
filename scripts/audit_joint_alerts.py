"""Export target-specific alert outcomes from a saved joint diagnostic replay."""
import argparse
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from drone_rescue.evaluation.video_alerts import (
    AlertSettings, evaluate_videos, replay_alerts, interpolate_box, flag_overlapping_alerts,
)
from drone_rescue.tracking.geometry import iou
from scripts.run_joint_video import file_sha256


def audit(row, settings):
    observations = {(f, k): b for f, k, b in row.get("boxes", [])}
    events = []
    for item in flag_overlapping_alerts(row, replay_alerts(row, settings), settings.cooldown):
        t = item["frame_index"]
        box = observations.get((t, item["track_id"]))
        target = next((interpolate_box(keys, t) for (a, b), keys in
                       zip(row["events"], row.get("event_targets", []), strict=True) if a <= t < b), None)
        overlap = iou(box, target) if target and box else None
        status = "outside" if target is None else "missing" if not box else "hit" if overlap >= .3 else "mismatch"
        events.append(dict(item, status=status, box=box, target=target, overlap=overlap,
                           source_frame=t + row["start_frame"]))
    return events


def panel(row, events):
    if file_sha256(Path(row["video"])) != row["video_sha256"]:
        raise ValueError("video changed")
    frames = []
    cap = cv2.VideoCapture(row["video"])
    try:
        for event in events:
            cap.set(cv2.CAP_PROP_POS_FRAMES, event["source_frame"])
            ok, frame = cap.read()
            if not ok:
                raise ValueError("frame missing")
            h, w = frame.shape[:2]
            image = cv2.resize(frame, (960, round(h * 960/w)))
            height = image.shape[0]
            color = (87, 219, 135) if event["status"] == "hit" else (54, 157, 250)
            for box, ink, width in [(event["target"], (255, 222, 70), 2), (event["box"], color, 3)]:
                x1, y1, x2, y2 = [round(v * s) for v, s in zip(box, (960, height, 960, height))]
                cv2.rectangle(image, (x1, y1), (x2, y2), ink, width)
            image = cv2.copyMakeBorder(image, 66, 0, 0, 0, cv2.BORDER_CONSTANT, value=(35, 26, 19))
            text = (f"{event['status'].upper()}     {event['source_frame']/row['fps']:.2f} s     "
                    f"Track {event['track_id']}     risk {event['risk']:.3f}     IoU {event['overlap']:.3f}")
            cv2.putText(image, text, (18, 27), 0, .72, color, 2, cv2.LINE_AA)
            cv2.putText(image, "Cyan = annotated actor     Colored box = YOLO + TCN alarm     Offline drill replay",
                        (18, 53), 0, .57, (235, 235, 235), 1, cv2.LINE_AA)
            frames.append(image)
    finally:
        cap.release()
    return cv2.vconcat(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--show-group")
    args = parser.parse_args()
    data = json.loads(args.trace.read_text())
    settings = AlertSettings(threshold=args.threshold, min_credit=data["min_credit"], cooldown=data["cooldown"])
    report = dict(trace_sha256=file_sha256(args.trace), threshold=args.threshold,
                  min_credit=settings.min_credit, diagnostic_only=True, results={}, details=[])
    for split, rows in data["video_traces"].items():
        report["results"][split] = evaluate_videos(rows, settings)
        for row in rows:
            events = audit(row, settings)
            report["details"].append(dict(group=row["group"], start=row["start_frame"], split=split, alerts=events))
            if args.show_group == row["group"]:
                selected = [e for e in events if e["target"] and e["box"]]
                if selected and not cv2.imwrite(str(args.out.with_suffix(".jpg")), panel(row, selected)):
                    raise OSError("failed to export annotated frames")
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
