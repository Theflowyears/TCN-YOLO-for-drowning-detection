"""Decode actual publisher training frames into phase-separated 10 Hz motion sequences."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import argparse
import json
from pathlib import Path
import re
import sys

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.build_training_index import to_windows
from scripts.historical_holdouts import protection, sha
from drone_rescue.temporal.motion import MOTION_PROFILE, motion_patch

DATA = ROOT/'data/external/mobdrone_video_expanded'


def decode(member, frames, annotations, window=16):
    clip = Path(member['member']).stem
    path = DATA/(clip+'.mp4')
    if not clip.startswith('DJI_0915_') or sha(path) != member['sha256']:
        raise ValueError(path)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    tracks = defaultdict(list)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 25 <= fps <= 35:
            raise ValueError((clip, fps))
        for n in range(len(frames)):
            if not cap.grab():
                raise ValueError((clip, n))
            width, height, key = frames[n]
            if not annotations.get(key):
                continue
            ok, image = cap.retrieve()
            if not ok or image.shape[:2] != (height, width):
                raise ValueError((clip, n))
            for track, (x, y, w, h) in annotations[key]:
                box = (max(x/width,0),max(y/height,0),min((x+w)/width,1),min((y+h)/height,1))
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                patch = motion_patch(image, box)
                if patch is not None:
                    tracks[track, n % 3].append((n, n/fps, box, patch))
    finally:
        cap.release()
    result = []
    for (track, phase), rows in tracks.items():
        for features, seq in to_windows(rows,window):
            if len(seq) == window:
                result.append((features,dict(clip=clip,sha256=member['sha256'],track=track,
                                             phase=phase,fps=fps,frames=[x[0] for x in seq])))
    print(clip,len(result),flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exclude',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--window',type=int,choices=(16,32),default=16)
    args = p.parse_args()
    cv2.setNumThreads(1)
    rows = json.loads(args.exclude.read_text())
    archive = protection(ROOT/'outputs/joint',rows)
    if archive['excluded'] or archive['missing']:
        raise ValueError('invalid supervised sources')
    blocked = set(archive['blocked']['hash']) | {r['sha256'] for r in rows}
    manifest = json.loads((DATA/'source.json').read_text())
    with (DATA/'annotations_person_coco_classes.json').open('rb') as f:
        if 'md5:'+file_digest(f,'md5').hexdigest() != manifest['annotation_md5']:
            raise ValueError('annotation digest')
        f.seek(0)
        coco = json.load(f)
    category = next(c['id'] for c in coco['categories'] if c['name']=='person')
    annotations = defaultdict(list)
    for a in coco['annotations']:
        track = a.get('attributes',{}).get('track_id')
        if track is not None and a['category_id']==category and not a.get('iscrowd'):
            annotations[a['image_id']].append((track,a['bbox']))
    frames = defaultdict(dict)
    for r in coco['images']:
        name,n = Path(r['file_name']).stem.rsplit('_',1)
        frames[name.replace('0007_40m','0007_40')][int(n)] = (r['width'],r['height'],r['id'])
    del coco
    members = [m for m in manifest['members'] if m['sha256'] not in blocked
               and Path(m['member']).stem.casefold() not in archive['blocked']['video']]
    args.out.mkdir(parents=True,exist_ok=False)
    with ThreadPoolExecutor(2) as pool:
        chunks = pool.map(lambda m:decode(m,frames[Path(m['member']).stem],annotations,args.window),members)
        values, records = zip(*(pair for chunk in chunks for pair in chunk))
    clips = [r['clip'] for r in records]
    groups = [re.sub(r'm_\d+$','m',c) for c in clips]
    val = set(sorted(set(groups))[3::12])
    ids = {'train':set(),'val':set()}
    with (args.out/'windows.jsonl').open('w') as f:
        for r,g in zip(records,groups,strict=True):
            split = 'val' if g in val else 'train'
            ids[split].update((r['sha256'],i) for i in r['frames'])
            print(json.dumps(dict(r,split=split)),file=f)
    if ids['train'] & ids['val'] or not all(ids.values()):
        raise ValueError('invalid reconstruction split')
    torch.save(dict(features=torch.stack(values),clips=clips,feature_profile=MOTION_PROFILE,
                    window=args.window,source_groups=['mobdrone:official_training']),args.out/'pretrain.pt')
    result = dict(windows=len(values),window=args.window,clips=len(set(clips)),unique={k:len(v) for k,v in ids.items()})
    (args.out/'summary.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    main()
