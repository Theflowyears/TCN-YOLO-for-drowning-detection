"""Same-window replay. Select thresholds on validation only, then report regression."""
import argparse
from collections import Counter
from pathlib import Path
import json
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from drone_rescue.data.manifest import source_group_identity
from drone_rescue.evaluation.video_alerts import AlertSettings, evaluate_videos, replay_alerts, interpolate_box
from drone_rescue.inference.cooperation import TrackGate, match_people, route_heads, SignalGate, match_signals
from drone_rescue.temporal.tcn import load_tcn_checkpoint
from drone_rescue.temporal.motion import MOTION_PROFILE
from drone_rescue.tracking.geometry import iou
from scripts.run_joint_video import file_sha256, read_manifest


@torch.inference_mode()
def infer(row, model, temperature):
    if not row["evidence"]:
        return []
    x, m = row["features"], row["mask"]
    if len(x) != len(row["evidence"]):
        raise ValueError("misaligned evidence")
    window, steps = model(x, m)
    last = steps[torch.arange(len(x)), m.sum(1) - 1]
    return (torch.stack((window, last), 1) / temperature).softmax(-1)[:, :, 1].tolist()


def transform(row, heads, gate, verified=None, signals=None):
    tracks, scores, boxes = {}, [], []
    reasons = Counter()
    arms = {}
    for (t, key, confidence, _, box), (window, last) in zip(row["evidence"], heads, strict=True):
        if gate:
            if key not in tracks:
                tracks[key] = TrackGate(row["config"]["confidence"])
            decision = tracks[key].update(t / row["fps"], box, confidence, window, last,
                                          verified=None if verified is None else key in verified[t])
            score = decision.risk
            if signals is not None:
                if key not in arms:
                    arms[key] = SignalGate()
                score = arms[key].update(t / row["fps"], key in signals[t], score)
            reasons[decision.reason] += 1
        else:
            score = last
        scores.append((t, key, score))
        boxes.append((t, key, box))
    meta = {k: row[k] for k in ("fps", "frame_count", "events", "group", "split", "start_frame")}
    meta["event_targets"] = row["event_targets"] if row["events"] else []
    return dict(meta, scores=scores, boxes=boxes, reasons=dict(reasons))


def inspect_events(rows, settings):
    result = []
    for row in rows:
        alerts = replay_alerts(row, settings)
        scores = {(t, key): p for t, key, p in row["scores"]}
        events = []
        for (a, b), target in zip(row["events"], row["event_targets"], strict=True):
            matches = {(t, k) for t, k, box in row["boxes"]
                       if a <= t < b and iou(box, interpolate_box(target, t)) >= .3}
            hits = [s for s in alerts if (s["frame_index"], s["track_id"]) in matches]
            events.append(dict(hit=bool(hits), frames=len({t for t, _ in matches}),
                               max_target=max((scores[key] for key in matches), default=None)))
        result.append(dict(group=row["group"], start_frame=row["start_frame"], events=events,
                           alerts=alerts, gate=row["reasons"]))
    return result


def evaluate(rows, frozen=None):
    val = [r for r in rows if r["split"] == "val"]
    regression = [r for r in rows if r["split"] == "test"]
    def rank(m, settings):
        valid = m["event_recall"] > 0 and m["false_alerts_per_minute"] <= 1
        return (valid, m["video_balanced_accuracy"], m["event_recall"],
                -m["false_alerts_per_minute"], settings.min_credit, settings.threshold)
    if frozen is not None:
        metrics = evaluate_videos(val, frozen)
        return dict(dev_feasible=rank(metrics, frozen)[0], threshold=frozen.threshold,
                    min_credit=frozen.min_credit, val=metrics, regression=evaluate_videos(regression, frozen),
                    diagnostics=inspect_events(val + regression, frozen))
    options = []
    for credit in (3, 5, 7, 9):
        for threshold in range(41, 100):
            settings = AlertSettings(min_credit=credit, threshold=threshold / 100)
            metrics = evaluate_videos(val, settings)
            options.append((rank(metrics, settings), metrics, settings))
    key, metrics, chosen = max(options, key=lambda r: r[0])
    return dict(dev_feasible=key[0], threshold=chosen.threshold, min_credit=chosen.min_credit,
                val=metrics, regression=evaluate_videos(regression, chosen),
                diagnostics=inspect_events(val + regression, chosen))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--poses", type=Path)
    parser.add_argument("--require-head", action="store_true")
    parser.add_argument("--aerial", type=Path)
    parser.add_argument("--baseline-aerial", type=Path)
    parser.add_argument("--frozen", type=Path, help="reuse threshold and credit from a previous audit")
    for name in ("cache", "manifest", "baseline", "candidate", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    digest = file_sha256(args.manifest)
    entries = read_manifest(args.manifest)
    rows = []
    for i, entry in enumerate(entries):
        row = torch.load(args.cache / f"{i:03}.pt", map_location="cpu", weights_only=True)
        if (row["manifest"] != digest or not row["config"]["cooperative"]
                or any(row[k] != v for k, v in entry.items() if k != "video")
                or (rows and any(row[k] != rows[0][k] for k in ("detector", "config", "min_length")))):
            raise ValueError("incompatible cache")
        rows.append(row)
    report = dict(manifest=digest, detector=rows[0]["detector"], config=rows[0]["config"], results={})
    frozen = None
    if args.frozen:
        audit = json.loads(args.frozen.read_text())
        frozen = AlertSettings(threshold=audit["threshold"], min_credit=audit["min_credit"])
        report["frozen"] = file_sha256(args.frozen)
    matched = []
    arms = []
    if args.poses:
        poses = json.loads(args.poses.read_text())
        if poses["manifest"] != digest:
            raise ValueError("pose manifest mismatch")
        report["pose_weights"] = poses["weights"]
        for row, joints in zip(rows, poses["rows"], strict=True):
            boxes = {}
            for t, key, _, _, box in row["evidence"]:
                boxes.setdefault(t, {})[key] = box
            arms.append({t: match_signals(tracks, joints[str(t)], require_head=args.require_head)
                         for t, tracks in boxes.items()})
    if args.review:
        review = json.loads(args.review.read_text())
        if review["manifest"] != digest:
            raise ValueError("wrong review manifest")
        report["review"] = review["weights"]
        for row, persons in zip(rows, review["rows"], strict=True):
            tracks = {}
            for t, key, _, _, box in row["evidence"]:
                tracks.setdefault(t, {})[key] = box
            matched.append({t: match_people(boxes, persons[str(t)]) for t, boxes in tracks.items()})
    branches = [(tag, path) for tag, path in (("baseline_aerial", args.baseline_aerial),
                ("original", args.baseline), ("aerial", args.aerial), ("paired", args.candidate)) if path]
    for tag, path in branches:
        model, ckpt = load_tcn_checkpoint(path)
        groups = {source_group_identity(g) for g in ckpt["training_groups"]}
        if not groups or groups.intersection(source_group_identity(r["group"]) for r in rows):
            raise ValueError("training group overlap or missing provenance")
        if (ckpt["feature_profile"] != MOTION_PROFILE or ckpt["min_length"] != rows[0]["min_length"]
                or any(r["evidence"] and r["mask"].shape[1] != ckpt["window"] for r in rows)):
            raise ValueError("incompatible TCN")
        report[tag] = file_sha256(path)
        heads = [infer(row, model, ckpt["temperature"]) for row in rows]
        if tag in ("aerial", "baseline_aerial"):
            if ckpt.get("branch") != "aerial":
                raise ValueError("aerial branch required")
            distant = heads
            continue
        if (tag == "paired" and args.aerial) or (tag == "original" and args.baseline_aerial):
            if ckpt.get("branch") != "surface":
                raise ValueError("surface TCN required alongside aerial weights")
            heads = [[route_heads(e[-1], s, a) for e, s, a in zip(row["evidence"], surface, aerial, strict=True)]
                     for row, surface, aerial in zip(rows, heads, distant, strict=True)]
        modes = ["last", "gate"] + (["review"] if args.review else [])
        if args.poses:
            modes = ["signal"] + (["review_signal"] if args.review else [])
        for mode in modes:
            name = tag + "_" + mode
            result = evaluate([transform(r, h, mode != "last", matched[i] if mode.startswith("review") else None,
                                         arms[i] if mode.endswith("signal") else None)
                               for i, (r, h) in enumerate(zip(rows, heads, strict=True))], frozen)
            report["results"][name] = result
            print(name, result["threshold"], result["min_credit"], result["dev_feasible"],
                  [(result[s]["confusion"], result[s]["false_alerts"]) for s in ("val", "regression")], flush=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
