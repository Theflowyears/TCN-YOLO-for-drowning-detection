"""Construct traceable supervised training sequences from reviewed anchor intervals."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from scripts.historical_holdouts import protection
from drone_rescue.data.manifest import source_group_identity
from drone_rescue.inference.cooperation import match_track_poses
from drone_rescue.inference.pose import detect as detect_pose
from drone_rescue.temporal.appearance import FeatureBackbone, _normalize_batch, crop_target
from drone_rescue.temporal.motion import (
    MOTION_PROFILE, MULTIMODAL_DIM, MULTIMODAL_PROFILE,
    motion_patch, motion_descriptor, pose_descriptor, project_appearance,
)
from drone_rescue.temporal.kinematics import kinematic_features

J = ROOT/"outputs/joint"
BASE = J/"maritime_pretraining"


def examples(path, anchors, hz, *, pose_sess=None, multimodal=False):
    times = np.array(anchors, dtype=float)
    if (times.ndim!=2 or times.shape[1]!=5 or len(times)<2 or not np.isfinite(times).all()
            or times[0,0]<0 or np.any(np.diff(times[:,0])<=0) or np.any(times[:,1:]<0)
            or np.any(times[:,1:]>1) or np.any(times[:,1:3]>=times[:,3:5])):
        raise ValueError("invalid interval")
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not fps>0:
            raise ValueError(path)
        first, last = int(np.ceil(times[0,0]*fps)),int(times[-1,0]*fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        next_sample = first
        for i in range(first,last+1):
            if not cap.grab():
                raise OSError(f"unreadable frame {i} at {path}")
            if i < round(next_sample):
                continue
            next_sample += max(1,fps/hz)
            t = i/fps
            j = np.searchsorted(times[:,0], t)
            if 0<j<len(times) and times[j,0]-times[j-1,0] > 1.0:
                continue
            box = [float(np.interp(t, times[:,0], col)) for col in times.T[1:]]
            ok, image = cap.retrieve()
            if not ok:
                raise OSError(path)
            patch = motion_patch(image, box)
            if patch is None:
                continue
            if not multimodal:
                yield i,t,box,patch,None,None
                continue
            crop = crop_target(image, box)
            if crop is None:
                continue
            joints = None
            if pose_sess is not None:
                joints = match_track_poses({"t": tuple(box)}, list(detect_pose(pose_sess, image))).get("t")
            yield i,t,box,patch,joints,cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def sequences(rows):
    chunk = []
    for row in rows:
        if chunk and row[1]-chunk[-1][1] > .40001:
            yield chunk
            chunk = []
        chunk.append(row)
    if chunk:
        yield chunk


def to_windows(rows, window, *, backbone=None, device="cpu"):
    for seq in sequences(rows):
        if len(seq)<5:
            continue
        kin = kinematic_features([x[2] for x in seq], [x[1]*30 for x in seq])
        app_embs = None
        if backbone is not None:
            with torch.inference_mode():
                app_embs = backbone(_normalize_batch([x[5] for x in seq]).to(device)).float().cpu().numpy()
        feat = []
        for i,x in enumerate(seq):
            prev = seq[i-1] if i else None
            gap = 30*(x[1]-prev[1]) if prev else 3
            app = motion_descriptor(x[3], prev[3] if prev else None, gap)
            parts = [app, kin[i]]
            if app_embs is not None:
                parts.append(pose_descriptor(x[2], x[4], prev[4] if prev else None, gap))
                parts.append(project_appearance(app_embs[i]))
            feat.append(np.concatenate(parts))
        stop = max(0,len(seq)-window)
        for start in sorted({*range(0,stop+1,5),stop}):
            yield torch.as_tensor(np.array(feat[start:start+window]),dtype=torch.float32),seq[start:start+window]


def phase_windows(rows, window, phases, *, backbone=None, device="cpu"):
    # Interleave real frames into independent streams, keeping the inference cadence.
    streams = [[] for _ in range(phases)]
    for i, row in enumerate(rows):
        streams[i % phases].append(row)
    for stream in streams:
        if backbone is None:
            yield from to_windows(stream, window)
        else:
            yield from to_windows(stream, window, backbone=backbone, device=device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phases', type=int, choices=(1,2,3), default=1)
    parser.add_argument('--hz', type=int, choices=(10, 15, 30), default=10)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window",type=int,choices=[8,16,32],default=16)
    parser.add_argument("--profile",choices=(MOTION_PROFILE, MULTIMODAL_PROFILE),default=MOTION_PROFILE)
    parser.add_argument("--device",default="cpu")
    parser.add_argument('--weak-controls',type=Path,help='experimental swimming intervals, no formal credit')
    parser.add_argument("--extra",type=Path,help="reviewed JSON list with path, sha256, group, view, label, role, anchors")
    parser.add_argument("--auto-extra",type=Path,help="research-only auto_high_conf JSON list (never sets reviewed=true)")
    parser.add_argument('--pool-controls',action='store_true',help='include previously annotated Malta normal swimming intervals')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    cv2.setNumThreads(1)
    holdout=json.loads((J/"maritime-waterborne-rescue-diagnostic.json").read_text())
    blocked={source_group_identity(r["group"]) for r in holdout}
    protected={Path(r["video"]).stem for r in holdout}
    forbidden_digests=set()
    for r in holdout:
        with (J/r["video"]).open("rb") as f:
            forbidden_digests.add(hashlib.file_digest(f,"sha256").hexdigest())
    records=[]
    for filename,view,folder in [("online_motion","surface","dvids_water_rescue"),
                                 ("both_motion","aerial","mobdrone_video_expanded")]:
        for item in json.loads((BASE/(filename+".json")).read_text())["sources"]:
            if not item.get("anchors"):
                continue
            records.append(dict(item, path=str(ROOT/"data/external"/folder/(str(item["video"])+".mp4")),
                                view=view,role="proxy_float" if view=="aerial" and item["label"] else
                                "drill" if item["label"] else "control"))
    if args.pool_controls:
        wave=json.loads((J/'tcn_malta_pool_wave9/source_summary.json').read_text())
        for item in wave['sources']:
            if item['label']!='ordinary swimming strokes' or not item['anchors']:
                raise ValueError('unexpected pool control')
            source=ROOT/'data/external/malta_swimming_sample'/item['file']
            records.append(dict(item,path=str(source),video=source.stem,license=wave['license'],
                                view='surface',role='control',label=0))
    if args.extra:
        for r in json.loads(args.extra.read_text()):
            if r.get("reviewed") is not True or r.get("split")!="train" or not r.get("license"):
                raise ValueError("review and license required")
            records.append(r)
    if args.auto_extra:
        for r in json.loads(args.auto_extra.read_text()):
            if r.get("reviewed") is not False or r.get("audit_tier")!="auto_high_conf" or r.get("split")!="train" or not r.get("license"):
                raise ValueError("auto_high_conf tier with reviewed=false and license required")
            records.append(r)
    if args.weak_controls:
        for r in json.loads(args.weak_controls.read_text()):
            if (r.get('role')!='weak_swim_control' or r.get('reviewed') is not False
                    or r.get('split')!='train' or r.get('label')!=0 or not r.get('license')
                    or not r.get('review_scope') or r.get('view')!='surface'):
                raise ValueError('only explicitly weak swimming controls are permitted')
            records.append(r)
    historical=protection(J,records)
    if historical['missing']:
        raise ValueError('incomplete historical holdout inventory')
    excluded=set(historical['excluded'])
    historical['excluded_tracks']=[records[i] for i in sorted(excluded)]
    (args.out/'history.json').write_text(json.dumps(historical,indent=2))
    records=[r for i,r in enumerate(records) if i not in excluded]
    multimodal = args.profile == MULTIMODAL_PROFILE
    backbone = FeatureBackbone().to(args.device).eval() if multimodal else None
    pose_sess = None
    if multimodal:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        pose_sess = ort.InferenceSession(str(ROOT / "weights/pretrained/yolo11n-pose.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    hashes, windows, info, frames = {}, [], [], {}
    for k,r in enumerate(records):
        path=Path(r["path"])
        if path not in hashes:
            with path.open("rb") as f:
                hashes[path]=hashlib.file_digest(f,"sha256").hexdigest()
        if (hashes[path]!=r["sha256"] or hashes[path] in forbidden_digests or path.stem in protected
                or source_group_identity(r["group"]) in blocked or "DJI_0804" in path.name):
            raise ValueError(f"held-out or unverified source {path}")
        if r["view"] not in ("surface","aerial") or r["label"] not in (0,1):
            raise ValueError("unknown view or class")
        for x,seq in phase_windows(examples(path,r["anchors"],args.hz,pose_sess=pose_sess,multimodal=multimodal),args.window,args.phases,backbone=backbone,device=args.device):
            ids=[]
            for i,t,box,*_ in seq:
                key=(r["sha256"],i,k)
                frames[key]=dict(group=r["group"],source_sha256=r["sha256"],frame=i,
                        time=t,track=k,box=box,role=r["role"],label=r["label"],view=r["view"])
                ids.append(i)
            windows.append(x)
            info.append(dict(group=r["group"],view=r["view"],label=r["label"],track=k,
                             role=r["role"],sha256=r["sha256"],frame_ids=ids))
    lengths=torch.tensor([len(x) for x in windows])
    labels=torch.tensor([w["label"] for w in info])
    feat_dim = MULTIMODAL_DIM if multimodal else 32
    torch.save(dict(features=torch.cat(windows),mask=torch.arange(args.window)<lengths[:,None],
                    labels=labels,frame_y=torch.repeat_interleave(labels,lengths),lengths=lengths,
                    track_ids=[str(w["track"]) for w in info],groups=[w["group"] for w in info],
                    splits=["train"]*len(info),views=[w["view"] for w in info],
                    frame_ids=[w["frame_ids"] for w in info],source_sha256=[w["sha256"] for w in info],
                    window=args.window,feature_dim=feat_dim,feature_profile=args.profile),args.out/"features.pt")
    (args.out/"frames.jsonl").write_text("".join(json.dumps(v)+"\n" for v in frames.values()))
    (args.out/"windows.json").write_text(json.dumps(info))
    (args.out/"sources.json").write_text(json.dumps(records))
    report=dict(weak_controls=bool(args.weak_controls),auto_audited=bool(args.auto_extra),sample_hz=args.hz,phases=args.phases,historical_exclusions=len(excluded),windows=len(info),groups=len({w["group"] for w in info}),
                unique_source_frames=len({k[:2] for k in frames}),role_observations=dict(Counter(r["role"] for r in frames.values())))
    (args.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()

