"""Compare frozen alert decisions on the exact same per-person evidence."""
import argparse
from itertools import groupby
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from drone_rescue.inference.cooperation import ApproachGate
from drone_rescue.evaluation.video_alerts import AlertSettings, evaluate_videos
from scripts.audit_joint_alerts import audit
from scripts.run_joint_video import file_sha256


def rescore(row):
    gate = ApproachGate()
    boxes = {(t, k): b for t, k, b in row["boxes"]}
    scores = []
    for t, batch in groupby(row["scores"], lambda b: b[0]):
        samples = list(batch)
        factors = gate.update(t / row["fps"], {key: boxes[t, key] for _, key, _ in samples})
        scores.extend((t, key, p * factors[key]) for _, key, p in samples)
    return dict(row, scores=scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threshold", type=float, required=True)
    args = p.parse_args()
    data = json.loads(args.trace.read_text())
    settings = AlertSettings(threshold=args.threshold, min_credit=data["min_credit"], cooldown=data["cooldown"])
    report = dict(threshold=args.threshold, trace_hash=file_sha256(args.trace), diagnostic_only=True)
    for split, rows in data["video_traces"].items():
        modified = [rescore(row) for row in rows]
        report[split] = dict(before=evaluate_videos(rows, settings), after=evaluate_videos(modified, settings),
                             alerts=[audit(row, settings) for row in modified])
        print(split, report[split]["after"])
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
