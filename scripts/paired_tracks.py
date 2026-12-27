"""Build aligned 40/40/20 training triples from signed, source-held-out predictions.
Each JSONL row represents one reviewed person interval and a sequence of
{frame,gt,det,track_id} observations. Boxes are normalized xyxy. No gap filling.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import random
import numpy as np
import cv2
import torch
from prepare_dual import components,sha,canonical,read
from scripts.train_video_clip_head import load_blocked_groups
from scripts.build_training_index import to_windows
from drone_rescue.temporal.motion import motion_patch,MOTION_PROFILE
from drone_rescue.tracking.geometry import iou


def validate(row,fold):
    group=row['canonical_group']
    if (row.get('reviewed') is not True or row.get('license_ok') is not True or row.get('auto_proposal')
        or row['role'] in ('unknown','proxy_float','weak_swim_control','auto_drill_active','')
        or row['split']!='train' or row['view'] not in ('surface','aerial')
        or type(row['label'])!=int or row['label'] not in (0,1)):
        raise ValueError('unreviewed role')
    if (group not in set(map(canonical,fold['heldout_groups'])) or group in set(map(canonical,fold['train_groups']))
        or row['source_sha256'] in fold['train_sha256'] or not fold['train_sha256']
        or row['detector_sha256']!=fold['detector_sha256'] or not fold['train_groups']):
        raise ValueError('missing or overlapping prediction lineage')


def spans(rows,fps):
    part=[]
    last=-1
    for r in rows:
        n=r['frame']
        if type(n)!=int or n<=last or n<0:
            raise ValueError('invalid frame')
        for box in (r['gt'],r.get('det')):
            if box is not None:
                x,y,u,v=box
                if not (0<=x<u<=1 and 0<=y<v<=1):
                    raise ValueError('invalid box')
        valid=r.get('det') is not None and r.get('track_id') is not None and iou(r['gt'],r['det'])>=.3
        if part and (not valid or n-last>.400001*fps or part[-1]['track_id']!=r['track_id']):
            yield part
            part=[]
        if valid:
            part.append(r)
        last=n
    if part:
        yield part


def assemble(rows,folds,window=16):
    blocked=set(map(canonical,load_blocked_groups()))
    rng=random.Random(42)
    pairs=[]
    for r in components(rows):
        validate(r,folds[str(r['fold'])])
        if r['canonical_group'] in blocked or sha(r['path'])!=r['source_sha256']:
            raise ValueError('blocked or changed recording')
        cap=cv2.VideoCapture(r['path'])
        try:
            fps=cap.get(cv2.CAP_PROP_FPS)
            if not 0<fps<1000:
                raise ValueError('invalid fps')
            for seq in spans(r['observations'],fps):
                if len(seq)<window:
                    continue
                offsets=[np.subtract(o['det'],o['gt']) for o in seq]
                streams=[[],[],[]]
                for o in seq:
                    f=o['frame']
                    if not cap.set(cv2.CAP_PROP_POS_FRAMES,f):
                        raise ValueError('seek failure')
                    ok,image=cap.read()
                    if not ok:
                        raise ValueError('decode failure')
                    jitter=np.clip(np.add(o['gt'],rng.choice(offsets)),0,1).tolist()
                    if iou(jitter,o['gt'])<.3:
                        jitter=o['det']
                    for line,box in zip(streams,(o['gt'],o['det'],jitter)):
                        patch=motion_patch(image,box)
                        if patch is None:
                            raise ValueError('invalid crop')
                        line.append((f,f/fps,box,patch))
                for group in zip(*(to_windows(x,window) for x in streams),strict=True):
                    pairs.append((r,group))
        finally:
            cap.release()
    # One jitter window per two aligned pairs. Exclude the entire last pair if odd.
    rng.shuffle(pairs)
    pairs=pairs[:len(pairs)//2*2]
    samples=[(r,k,*group[k]) for i,(r,group) in enumerate(pairs) for k in range(2+i%2)]
    if not samples:
        raise ValueError('insufficient reviewed pairs')
    counts=Counter(r['canonical_group'] for r,*_ in samples)
    if max(counts.values())>.15*len(samples):
        raise ValueError('source cap exceeded, add independent groups')
    labels=torch.tensor([r['label'] for r,*_ in samples])
    return dict(features=torch.cat([x for _,_,x,_ in samples]),mask=torch.ones(len(samples),window,dtype=torch.bool),
        labels=labels,frame_y=labels.repeat_interleave(window),lengths=torch.full((len(samples),),window),
        groups=[r['canonical_group'] for r,*_ in samples],splits=['train']*len(samples),
        views=[r['view'] for r,*_ in samples],track_ids=[r['track_id'] for r,*_ in samples],
        frame_ids=[[f[0] for f in seq] for *_,seq in samples],source_sha256=[r['source_sha256'] for r,*_ in samples],
        sample_kind=[('manual','prediction','perturbation')[k] for _,k,*_ in samples],
        feature_profile=MOTION_PROFILE,feature_dim=32,window=window)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('rows','folds','out'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    data=assemble([json.loads(s) for s in args.rows.read_text().splitlines()],read(args.folds))
    with args.out.open('xb') as f:
        torch.save(data,f)
