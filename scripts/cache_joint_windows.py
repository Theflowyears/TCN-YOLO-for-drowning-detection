"""Cache detector-aligned TCN windows for controlled offline comparisons."""
import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from drone_rescue.inference.joint import JointScorer
from scripts.run_joint_video import read_manifest, file_sha256


class WindowRecorder(JointScorer):
    def record(self, model, args):
        self.windows.extend(zip(*(v.cpu().clone() for v in args), strict=True))

    def _score_frame(self, frame, index, tracks, *args, **kwargs):
        scores = super()._score_frame(frame, index, tracks, *args, **kwargs)
        by_id = {t.track_id: t for t in tracks}
        for _, key, _ in scores:
            track = by_id[key]
            self.evidence.append((index, key, track.last_confidence, track.samples[-1].class_id, track.bbox))
        return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "detector", "temporal", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--legacy-tracks", action="store_true")
    args = parser.parse_args()
    config = dict(confidence=.18, tracking_confidence=.06, imgsz=768, tiled=True,
                  cooperative=not args.legacy_tracks)
    model = WindowRecorder(args.detector, args.temporal, device=args.device, **config)
    if not model.use_motion or model.class_aware:
        raise ValueError("expected motion TCN and single-class YOLO")
    model.temporal.register_forward_pre_hook(model.record)
    entries = read_manifest(args.manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    for i, entry in enumerate(entries):
        path = args.out / f"{i:03}.pt"
        model.windows, model.evidence = [], []
        row = model.score_video(entry["video"], start_frame=entry["start_frame"], end_frame=entry["end_frame"],
                                sample_hz=10, batch_size=6, max_age=14)
        if len(model.windows) != len(model.evidence):
            raise RuntimeError("wrong window alignment")
        row.pop("scores")
        row.update(entry)
        row["video"] = str(row["video"])
        row.update(evidence=model.evidence, detector=file_sha256(args.detector), config=config,
                   manifest=file_sha256(args.manifest), min_length=model.min_length)
        if model.windows:
            x, mask = zip(*model.windows)
            row.update(features=torch.stack(x), mask=torch.stack(mask))
        torch.save(row, path)
        print(i, entry["group"], len(model.evidence), flush=True)


if __name__ == "__main__":
    main()
