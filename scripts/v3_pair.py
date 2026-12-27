"""Rebuild windows from reviewed frame records and genuine group-held-out detector output."""
from collections import Counter,defaultdict
import json,math,random
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from paired_tracks import sha,read,canonical,components,load_blocked_groups,iou,motion_patch,MOTION_PROFILE
from drone_rescue.temporal.motion import motion_descriptor
from drone_rescue.temporal.kinematics import kinematic_features
from drone_rescue.training.train import _dense_payload

def align(targets,detections):
    hits={}
    if len({d['track_id'] for d in detections})!=len(detections):
        raise ValueError('repeated predicted identity')
    if targets and detections:
        scores=np.array([[iou(t['gt'],d['box']) for d in detections] for t in targets])
        ri,ci=linear_sum_assignment(np.where(scores>=.30,1-scores,1e6))
        for i,j in zip(ri,ci):
            if scores[i,j]<.30: continue
            # Global assignment may sacrifice a unique first choice to increase
            # cardinality. Never use a displaced match as supervision.
            if any(scores[i,j]-others.max(initial=-1)<.10-1e-9
                   for others in (np.delete(scores[i],j),np.delete(scores[:,j],i))):
                continue
            hits[i]=detections[j]
    return [hits.get(i) for i in range(len(targets))]

def split_track(samples,fps):
    seq=[]
    prev=-1
    last_hit=last_id=None
    for r in samples:
        f=r['frame']
        if type(f)!=int or f<=prev or f<0:
            raise ValueError('invalid frame order')
        if prev>=0 and abs((f-prev)-fps/10)>1.001:
            raise ValueError('missing clock slots: include explicit empty detections')
        d=r.get('detection')
        if seq and (r['person']!=seq[-1]['person'] or
                    (last_hit is not None and (f-last_hit)/fps>.400001) or
                    (d and last_id is not None and d['track_id']!=last_id)):
            yield seq
            seq=[]
            last_id=last_hit=None
        if d:
            last_id,last_hit=d['track_id'],f
        seq.append(r)
        prev=f
    if seq: yield seq

def features(slots):
    values=np.zeros((len(slots),32),dtype=np.float32)
    valid=[i for i,r in enumerate(slots) if r is not None]
    mask=np.zeros(len(slots),dtype=bool)
    if valid:
        kin=kinematic_features([slots[i][1] for i in valid],[slots[i][0]*30 for i in valid])
        prev=None
        for i,k in zip(valid,kin,strict=True):
            t,box,patch=slots[i]
            flow=motion_descriptor(patch,prev[2] if prev else None,(t-prev[0])*30 if prev else 3.)
            values[i]=np.concatenate((flow,k))
            mask[i]=True
            prev=slots[i]
    return torch.from_numpy(values),torch.from_numpy(mask)

def window_labels(labels,mask):
    target=torch.tensor(labels,dtype=torch.long)
    target[~mask]=-100
    if mask.sum()<3 or not mask[-1] or target[-1] not in (0,1):
        return None
    return target,int(target[-1])

def fold_check(r,fold):
    train={canonical(g) for g in fold['train_groups']}
    held={canonical(g) for g in fold['heldout_groups']}
    if (not train or not fold['train_sha256'] or train & held or r['canonical_group'] not in held or
        r['source_sha256'] in fold['train_sha256'] or r['detector_sha256']!=fold['detector_sha256'] or
        sha(fold['weights'])!=r['detector_sha256']):
        raise ValueError('detector lineage conflict')

def assemble(rows,folds,approved,window=16):
    if set(folds)!=set(map(str,range(5))):
        raise ValueError('need five detector folds')
    blocked=set(map(canonical,load_blocked_groups()))
    by_video=defaultdict(list)
    for row in components(rows):
        if row['split']!='train' or row['canonical_group'] in blocked or row['view'] not in ('surface','aerial'):
            raise ValueError('invalid training source')
        fold_check(row,folds[str(row['fold'])])
        by_video[row['source_sha256']].append(row)
    rng=random.Random(42)
    candidates=defaultdict(list)
    counts=Counter()
    for source,tracks in by_video.items():
        path=tracks[0]['path']
        if sha(path)!=source or len({t['fold'] for t in tracks})!=1:
            raise ValueError('wrong video or fold')
        cap=cv2.VideoCapture(str(path))
        try:
            fps=cap.get(cv2.CAP_PROP_FPS)
            if not 10<=fps<1000: raise ValueError('unsupported sample clock')
            by_frame=defaultdict(list)
            for t in tracks:
                for q in t['observations']:
                    key=(source,str(t['track_id']),q['frame'])
                    a=approved[key]
                    if (a['person']!=q['person'] or a['box']!=q['gt'] or
                        canonical(a['group'])!=t['canonical_group'] or a['view']!=t['view']):
                        raise ValueError('review alignment failure')
                    q['label']=a['label']
                    by_frame[q['frame']].append(q)
            offsets=[]
            for f,obs in sorted(by_frame.items()):
                if len({o['person'] for o in obs})!=len(obs) or any(o['detections']!=obs[0]['detections'] for o in obs):
                    raise ValueError('inconsistent per-frame detections')
                for q,d in zip(obs,align(obs,obs[0]['detections']),strict=True):
                    q['detection']=d
                    counts['observations']+=1
                    if d: offsets.append(np.subtract(d['box'],q['gt']))
                    else: counts['missing_or_ambiguous']+=1
            for t in tracks:
                for seq in split_track(t['observations'],fps):
                    if len(seq)<window:
                        counts['short_segments']+=1
                        continue
                    slots=[[],[],[]]
                    for q in seq:
                        f=q['frame']
                        if not cap.set(cv2.CAP_PROP_POS_FRAMES,f):raise ValueError('seek failed')
                        ok,image=cap.read()
                        if not ok:raise ValueError('decode failed')
                        d=q['detection']
                        gt=q['gt']
                        jitter=np.clip(np.add(gt,rng.choice(offsets)),0,1).tolist() if offsets else None
                        if jitter and iou(gt,jitter)<.3:jitter=None
                        for stream,b in zip(slots,[gt,d['box'] if d else None,jitter]):
                            patch=motion_patch(image,b) if b else None
                            stream.append(None if patch is None else (f/fps,b,patch))
                    streams=list(map(features,slots))
                    for start in range(0,len(seq)-window+1,5):
                        sl=slice(start,start+window)
                        data=[]
                        for x,m in streams:
                            y=window_labels([r['label'] for r in seq[sl]],m[sl])
                            if y is None:break
                            data.append((x[sl],m[sl],*y))
                        if len(data)==3:
                            candidates[t['view']].append((t,[r['frame'] for r in seq[sl]],data))
                        else:counts['excluded_windows']+=1
        finally: cap.release()
    samples=[]
    for view,items in candidates.items():
        rng.shuffle(items)
        selected=[(r,ids,k,*data[k]) for i,(r,ids,data) in enumerate(items[:len(items)//2*2]) for k in range(2+i%2)]
        groups=Counter(r['canonical_group'] for r,*_ in selected)
        if not groups or max(groups.values())>.15*len(selected):raise ValueError('source cap exceeded')
        samples.extend(selected)
    if not samples:raise ValueError('no reviewed pairs')
    pack=dict(label_mode='endpoint_v3',feature_profile=MOTION_PROFILE,feature_dim=32,window=window,
              features=torch.cat([s[3] for s in samples]),mask=torch.stack([s[4] for s in samples]),
              frame_y=torch.cat([s[5] for s in samples]),labels=torch.tensor([s[6] for s in samples]),
              lengths=torch.full((len(samples),),window),splits=['train']*len(samples),
              groups=[s[0]['canonical_group'] for s in samples],views=[s[0]['view'] for s in samples],
              track_ids=[s[0]['track_id'] for s in samples],source_sha256=[s[0]['source_sha256'] for s in samples],
              frame_ids=[s[1] for s in samples],sample_kind=[('manual','prediction','perturbation')[s[2]] for s in samples],
              coverage=dict(counts))
    _dense_payload(pack)
    return pack
