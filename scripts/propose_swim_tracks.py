"""Prepare unlabelled above-water track proposals. No implicit sign-off or class labels."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import cv2
import torch
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from scripts.build_training_index import to_windows
from drone_rescue.temporal.motion import motion_patch, MOTION_PROFILE
from drone_rescue.tracking.geometry import Detection
from drone_rescue.tracking.tracker import TrackManager


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def sources():
    data=ROOT/'data/external'
    old=data/'malta_swimming_sample'
    entries=[]
    for name, key in [('verified_downloads.json','clips'),('source.json','samples')]:
        meta=json.loads((old/name).read_text())
        entries.extend((old,r,meta['license']) for r in meta[key])
    for sidecar in sorted((data/'rescue_v2_candidates/malta').rglob('*.MP4.json')):
        meta=json.loads(sidecar.read_text())
        entries.append((sidecar.parent,meta,meta['license']))
    seen=set()
    for folder,row,license_name in entries:
        m=re.search(r'DIVE_(P\d+)_\w+_ABOVE_(\d{8})_',row['member'])
        if not m or row['sha256'] in seen:
            continue
        path=folder/row['file']
        if not path.is_file() or sha(path)!=row['sha256']:
            raise ValueError(f'unverified source {path}')
        seen.add(row['sha256'])
        yield dict(path=str(path),sha256=row['sha256'],group='malta:'+m[2],actor=m[1],
                   member=row['member'],license=license_name,reviewed=False)


def extract(model,path,device):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,8])
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not fps>=10:
        raise ValueError(path)
    tracks=TrackManager(max_age=int(.3*fps),min_hits=1,gate=.09,max_area_ratio=3.)
    rows=defaultdict(list)
    start=time.monotonic()
    try:
        sample=0
        declared=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        decoded=0
        for frame in range(declared):
            if not cap.grab():
                # Some camera files have edit lists whose nominal length includes a short tail.
                if decoded<declared*.90:
                    raise OSError(f'decode failed {path}:{frame}')
                break
            decoded+=1
            if frame < round(sample*fps/10):
                continue
            sample+=1
            ok,image=cap.retrieve()
            if not ok:
                raise OSError('frame unavailable')
            image=cv2.resize(image,(1280,720),interpolation=cv2.INTER_AREA)
            pred=model.predict(image,device=device,imgsz=768,classes=[0],conf=.32,verbose=False)[0].boxes
            det=[Detection(0,tuple(b),c) for b,c in zip(pred.xyxyn.tolist(),pred.conf.tolist(),strict=True)]
            for track in tracks.update(det,frame):
                if track.last_index!=frame:
                    continue
                patch=motion_patch(image,track.bbox)
                if patch is not None:
                    rows[track.track_id].append((frame,frame/fps,track.bbox,patch))
            if sample%10==0:
                time.sleep((time.monotonic()-start)*.26)
                start=time.monotonic()
    finally:
        cap.release()
    features,windows=[],[]
    for track,observations in rows.items():
        for x,seq in to_windows(observations,16):
            if len(x)!=16:
                continue
            features.append(x)
            windows.append(dict(track=track,frame_ids=[o[0] for o in seq],boxes=[o[2] for o in seq]))
    return dict(features=torch.stack(features) if features else torch.empty(0,16,32),windows=windows,fps=fps,declared=declared,decoded=decoded)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--new-only',action='store_true')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/'configs/cooperative_replay.json').read_text())['review_weights']
    weights=ROOT/cfg['path']
    if sha(weights)!=cfg['sha256']:
        raise ValueError('review detector changed')
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if 'cuda' in args.device:
        torch.cuda.set_per_process_memory_fraction(.50)
    model=YOLO(str(weights))
    report=[]
    for source in sources():
        if args.new_only and 'rescue_v2_candidates' not in Path(source['path']).parts:
            continue
        dest=args.out/(source['sha256']+'.pt')
        if dest.exists():
            pack=torch.load(dest,weights_only=True,map_location='cpu')
            if pack['source']!=source or pack['detector']!=cfg['sha256'] or pack['profile']!=MOTION_PROFILE:
                raise ValueError('proposal provenance mismatch')
        else:
            pack=extract(model,source['path'],args.device)
            pack.update(source=source,detector=cfg['sha256'],profile=MOTION_PROFILE)
            torch.save(pack,dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').replace(dest)
        count=len({n for w in pack['windows'] for n in w['frame_ids']})
        report.append(dict(source,decoded=pack['decoded'],declared=pack['declared'],incomplete=pack['decoded']!=pack['declared'],windows=len(pack['windows']),frames=count,pack_sha256=sha(dest)))
        print(source['member'],count,len(pack['windows']),flush=True)
        (args.out/'proposals.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
