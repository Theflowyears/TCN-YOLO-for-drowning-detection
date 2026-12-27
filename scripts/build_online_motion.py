"""Replay reviewed training intervals with the actual detector and tracker used for alerts."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.cache_joint_windows import WindowRecorder
from scripts.historical_holdouts import protection, identity
from scripts.run_joint_video import file_sha256, read_manifest
from drone_rescue.evaluation.video_alerts import interpolate_box
from drone_rescue.temporal.motion import MOTION_PROFILE
from drone_rescue.tracking.geometry import iou
from drone_rescue.data.build import concat_payloads
from drone_rescue.training.train import load_feature_payload


def verified_tracks(root):
    tracks = []
    for name in ("paired_rescue_sources_expanded", "paired_rescue_sources_waterborne"):
        tracks.extend(json.loads((root / f"{name}.json").read_text())["sources"])
    for name in ("tcn_openwater_kinematics_wave5", "tcn_openwater_kinematics_wave7"):
        for row in json.loads((root.parent / name / "source_summary.json").read_text())["sources"]:
            row["video"] = int(row["video"].split("/video/")[1].split("/")[0])
            tracks.append(row)
    for vid, start, end in ((967622, 19., 28.5), (967622, 337., 350.5),
                            (951049, 143., 144.5), (951049, 205., 209.5)):
        meta = json.loads((ROOT / f"data/external/dvids_water_rescue/{vid}.source.json").read_text())
        tracks.append(dict(video=vid, group=f"dvids:{vid}", label=0, sha256=meta["sha256"],
                           interval=[start, end], anchors=[]))
    return tracks


def aerial_tracks(root):
    media = ROOT / "data/external/mobdrone_video_expanded"
    sources = json.loads((media / "source.json").read_text())["members"]
    digests = {Path(row["member"]).stem: row["sha256"] for row in sources}
    annotations = json.loads((media / "annotations_person_coco_classes.json").read_text())
    person = next(c["id"] for c in annotations["categories"] if c["name"] == "person")
    boxes = {}
    for ann in annotations["annotations"]:
        if ann["category_id"] == person and not ann.get("iscrowd"):
            boxes.setdefault(ann["image_id"], []).append(ann["bbox"])
    index = {}
    for image in annotations["images"]:
        name, frame = Path(image["file_name"]).stem.rsplit("_", 1)
        if not name.startswith("DJI_0915_") or len(boxes.get(image["id"], ())) != 1:
            continue
        x, y, w, h = boxes[image["id"]][0]
        width, height = image["width"], image["height"]
        index.setdefault(name, {})[int(frame)] = [x/width, y/height, (x+w)/width, (y+h)/height]
    for folder in ("tcn_mobdrone_reviewed", "tcn_mobdrone_wave6"):
        for item in json.loads((root.parent / folder / "source_summary.json").read_text())["clips"]:
            name = item["video"]
            path = media / (name + ".mp4")
            cap = cv2.VideoCapture(str(path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            start, end = item["interval"]
            anchors = [[i/fps, *index[name][i]] for i in sorted(index[name]) if start <= i/fps < end]
            if len(anchors) < 5 or any(b[0]-a[0] > .4 for a, b in zip(anchors, anchors[1:])):
                continue
            yield dict(video=name, group="mobdrone:official_training", label=item["label"],
                       anchors=anchors, sha256=digests[name])


def collect(model, path, track, batch_size=6):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    anchors = [(t * fps, box) for t, *box in track["anchors"]]
    begin, end = track["interval"] if not anchors else (anchors[0][0] / fps, anchors[-1][0] / fps)
    start = round(begin * fps)
    model.evidence, model.windows = [], []
    model.score_video(path, sample_hz=10, start_frame=start, end_frame=round(end * fps),
                      batch_size=batch_size, max_age=14)
    records = []
    streak, last, frame_ids = {}, {}, {}
    for (t, key, _, _, box), (x, mask) in zip(model.evidence, model.windows, strict=True):
        matched = not anchors or iou(box, interpolate_box(anchors, t + start)) >= .30
        ids = frame_ids.setdefault(key, [])
        if not matched or (ids and (start+t-ids[-1])/fps > .40001):
            ids.clear()
        if matched:
            ids.append(t+start)
        streak[key] = len(ids)
        # First min_length-1 observations had no TCN score, so trim them too.
        count = min(int(mask.sum()), streak[key])
        if count < 5 or t - last.get(key, -fps) < .28 * fps:
            continue
        last[key] = t
        data = x[mask][-count:].clone()
        records.append((data, f"{track['video']}:{start}:{key}", track["group"], track["label"],
                        track["view"], ids[-count:], track["sha256"]))
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "detector", "temporal", "base", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--aerial", action="store_true")
    p.add_argument('--batch',type=int,default=6)
    p.add_argument('--predictions-only',action='store_true',help='omit ground-truth aligned base windows')
    p.add_argument("--hard-negatives", type=Path, help="reviewed negative-only interval list")
    p.add_argument("--reviewed-tracks", type=Path, help="JSON records with path, label, view and verified interval")
    args = p.parse_args()
    if args.batch<1:
        p.error('positive batch size required')
    if args.reviewed_tracks and (args.aerial or args.hard_negatives):
        p.error("supply one track source only")
    if args.aerial and args.hard_negatives:
        p.error("select one interval source")
    entries = read_manifest(args.manifest)
    forbidden = {identity(r["group"]) for r in entries}
    forbidden_hashes = {r["video_sha256"] for r in entries}
    folder = "mobdrone_video_expanded" if args.aerial else "dvids_water_rescue"
    if args.reviewed_tracks:
        tracks = json.loads(args.reviewed_tracks.read_text())
    elif args.hard_negatives:
        tracks = json.loads(args.hard_negatives.read_text())
        if not tracks or any(r["label"] != 0 or r["anchors"] or r["interval"][1] <= r["interval"][0]
                             for r in tracks):
            raise ValueError("negative-only review intervals required")
    else:
        tracks = list(aerial_tracks(args.base.parent) if args.aerial else verified_tracks(args.base.parent))
    if not args.reviewed_tracks:
        for row in tracks:
            row['path'] = str(ROOT / f"data/external/{folder}/{row['video']}.mp4")
    archives = protection(ROOT / 'outputs/joint', tracks)
    if archives['missing']:
        raise ValueError('incomplete historical holdout inventory')
    if archives['excluded']:
        raise ValueError(f"historically held out tracks: {archives['excluded']}")
    forbidden.update(archives['blocked']['group'])
    forbidden_hashes.update(archives['blocked']['hash'])
    base = load_feature_payload(args.base)
    if (set(base["splits"]) != {"train"} or base["feature_profile"] != MOTION_PROFILE
            or forbidden_hashes.intersection(base.get('source_sha256', []))
            or forbidden.intersection(identity(g) for g in base["groups"])):
        raise ValueError("expected train-only, source-separated local motion features")
    model = WindowRecorder(args.detector, args.temporal, confidence=.18, tracking_confidence=.06,
                           imgsz=768, tiled=True, device=args.device, cooperative=True)
    model.temporal.register_forward_pre_hook(model.record)
    records, summary = [], []
    for row in tracks:
        if args.reviewed_tracks:
            if (row.get("view") not in ("surface","aerial") or row.get("reviewed") is not True
                    or row.get("split")!="train" or not row.get("license") or row.get("label") not in (0,1)
                    or (row["label"] and not row.get("anchors"))):
                raise ValueError("reviewed training intervals with explicit views required")
            path = Path(row["path"])
            row.setdefault('video',path.stem)
            if not row.get('anchors') and (not row.get('interval') or row['interval'][1]<=row['interval'][0]):
                raise ValueError('reviewed background interval required')
            row.setdefault('anchors',[])
        else:
            row["view"] = "aerial" if args.aerial else "surface"
            path = ROOT / f"data/external/{folder}/{row['video']}.mp4"
        digest = file_sha256(path)
        if (digest != row["sha256"] or digest in forbidden_hashes
                or identity(row["group"]) in forbidden):
            raise ValueError(f"unverified or held-out source {path}")
        windows = collect(model, path, row,args.batch)
        print(row["video"], row["label"], len(windows), flush=True)
        summary.append(dict(row, windows=len(windows)))
        records.extend(windows)
    if not records:
        raise ValueError("no confirmed windows")
    xs, ids, groups, labels, views, frame_ids, digests = zip(*records)
    lengths = torch.tensor([len(x) for x in xs])
    w = model.window
    payload = dict(features=torch.cat(xs), track_ids=list(ids), groups=list(groups),
                   labels=torch.tensor(labels), frame_y=torch.repeat_interleave(torch.tensor(labels), lengths),
                   lengths=lengths, mask=torch.arange(w) < lengths[:, None], window=w,
                   feature_dim=model.feature_dim, splits=["train"] * len(xs))
    combined = payload if args.predictions_only else concat_payloads([base, payload])
    combined["feature_profile"] = MOTION_PROFILE
    for name,new in (("views",views),("frame_ids",frame_ids),("source_sha256",digests)):
        if args.predictions_only:
            combined[name]=list(new)
        elif name in base:
            combined[name] = list(base[name])+list(new)
        elif args.reviewed_tracks:
            raise ValueError(f"rebuild base with {name} provenance")
    torch.save(combined, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(dict(detector=file_sha256(args.detector),
        base=file_sha256(args.base), predictions_only=args.predictions_only, sources=summary, added=dict(Counter(labels))), indent=2))


if __name__ == "__main__":
    main()
