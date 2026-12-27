"""Build V3 pairs with a single continuous decode per source. Keep the hashed
v3_pair module unchanged for reproduction of earlier experiments."""
from collections import Counter,defaultdict
from pathlib import Path
import random

import cv2
import numpy as np
import torch

import v3_pair as base
import v3_pair_guard as guard


def decode(path,tracks,approved,rng,counts,clocks,window):
    source=tracks[0]['source_sha256']
    if any(Path(t['path']).resolve()!=path for t in tracks) or base.sha(path)!=source:
        raise ValueError('wrong source path or digest')
    cap=cv2.VideoCapture(str(path))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not 10<=fps<1000:
            raise ValueError('unsupported sample clock')
        frames=defaultdict(list)
        for t in tracks:
            obs=t['observations']
            if not obs:
                raise ValueError('empty trajectory')
            first=obs[0]['frame']
            for i,q in enumerate(obs):
                f=q['frame']
                if type(f)!=int or f<0 or f!=first+round(i*(fps/10)):
                    raise ValueError('10 Hz sample drift')
                a=approved[source,str(t['track_id']),f]
                if (a['person']!=q['person'] or a['box']!=q['gt'] or
                        base.canonical(a['group'])!=t['canonical_group'] or a['view']!=t['view']):
                    raise ValueError('review alignment failure')
                q['label']=a['label']
                frames[f].append(q)
        offsets=[]
        for f,obs in sorted(frames.items()):
            if len({o['person'] for o in obs})!=len(obs) or any(o['detections']!=obs[0]['detections'] for o in obs):
                raise ValueError('inconsistent per-frame detections')
            for q,d in zip(obs,base.align(obs,obs[0]['detections']),strict=True):
                q['detection']=d
                counts['observations']+=1
                if d:
                    offsets.append(np.subtract(d['box'],q['gt']))
                else:
                    counts['missing_or_ambiguous']+=1
        jobs=defaultdict(list)
        segments=[]
        for t in tracks:
            for seq in base.split_track(t['observations'],fps):
                if len(seq)<window:
                    counts['short_segments']+=1
                    continue
                slots=[[],[],[]]
                segments.append((t,seq,slots))
                for q in seq:
                    gt,d=q['gt'],q['detection']
                    jitter=np.clip(np.add(gt,rng.choice(offsets)),0,1).tolist() if offsets else None
                    if jitter and base.iou(gt,jitter)<.3:
                        jitter=None
                    jobs[q['frame']].append((slots,(gt,d['box'] if d else None,jitter)))
        if cap.get(cv2.CAP_PROP_POS_FRAMES)!=0:
            raise ValueError('need fresh decoder')
        times=[]
        for f in range(max(frames)+1):
            if not cap.grab():
                raise ValueError(f'short decode at {f}')
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
            if f not in frames:
                continue
            ok,image=cap.retrieve()
            if not ok or image is None:
                raise ValueError(f'missing pixels at {f}')
            for slots,boxes in jobs.get(f,()):
                for stream,b in zip(slots,boxes,strict=True):
                    patch=base.motion_patch(image,b) if b else None
                    stream.append(None if patch is None else (f/fps,b,patch))
        for t in tracks:
            ids=[q['frame'] for q in t['observations']]
            origin=times[ids[0]]
            interval=np.asarray(times[ids[0]:ids[-1]+1])
            if not np.isfinite(interval).all() or (np.diff(interval)<=0).any():
                raise ValueError('invalid sample timestamp')
            error=float(np.max(np.abs(interval-origin-np.arange(len(interval))/fps)))
            tolerance=min(.005,.25/fps)
            if abs(origin-ids[0]/fps)>=.5/fps or error>tolerance:
                raise ValueError('sample clock inconsistent with inference')
            clocks.append(dict(source_sha256=source,track_id=t['track_id'],fps=fps,
                               start_frame=ids[0],end_frame=ids[-1]+1,start_time_s=origin,
                               frames=len(interval),slots=len(ids),max_error_s=error,tolerance_s=tolerance))
        counts['decoded_unique_slots']+=len(frames)
        return segments
    finally:
        cap.release()


def select(items,counts):
    """Keep manual/prediction pairs even when their own jitter is unusable."""
    pairs=list(items)
    group_counts=Counter(t['canonical_group'] for t,_,_ in pairs)
    if len(pairs)%2:
        # One unmatched pair cannot contribute to an exact 40/40/20 mix.
        idx=max(range(len(pairs)),key=lambda i:(
            group_counts[pairs[i][0]['canonical_group']],len(pairs[i][2])<3,i))
        dropped=pairs.pop(idx)
        group_counts[dropped[0]['canonical_group']]-=1
        counts['unpaired_remainder']+=1
    quota=len(pairs)//2
    cap=5*quota*15//100
    if not quota or any(2*n>cap for n in group_counts.values()):
        raise ValueError('source cap exceeded')
    cap_left={g:cap-2*n for g,n in group_counts.items()}
    extra=set()
    for i in [*range(1,len(pairs),2),*range(0,len(pairs),2)]:
        t,_,data=pairs[i]
        g=t['canonical_group']
        if len(data)==3 and cap_left[g]>0:
            extra.add(i)
            cap_left[g]-=1
            if len(extra)==quota:
                break
    if len(extra)!=quota:
        raise ValueError('not enough usable perturbations under source cap')
    return [(r,ids,k,*data[k]) for i,(r,ids,data) in enumerate(pairs)
            for k in range(2+int(i in extra))]


def assemble(rows,folds,approved,window=16):
    owners=guard.validate_folds(rows,folds)
    blocked=set(map(base.canonical,base.load_blocked_groups()))
    sources=defaultdict(list)
    for r in rows:
        if r['split']!='train' or r['canonical_group'] in blocked or r['view'] not in ('surface','aerial'):
            raise ValueError('invalid training source')
        base.fold_check(r,folds[str(r['fold'])])
        sources[r['source_sha256']].append(r)
    counts=Counter()
    rng=random.Random(42)
    clocks=[]
    exclusions=[]
    candidates=defaultdict(list)
    for tracks in sources.values():
        path=Path(tracks[0]['path']).resolve()
        for t,seq,slots in decode(path,tracks,approved,rng,counts,clocks,window):
            streams=list(map(base.features,slots))
            for start in range(0,len(seq)-window+1,5):
                sl=slice(start,start+window)
                data=[]
                for x,m in streams:
                    y=base.window_labels([r['label'] for r in seq[sl]],m[sl])
                    if y is None:
                        break
                    data.append((x[sl],m[sl],*y))
                if len(data)>=2:
                    if len(data)==2:
                        counts['usable_pairs_without_jitter']+=1
                    candidates[t['view']].append((t,[r['frame'] for r in seq[sl]],data))
                else:
                    counts['excluded_windows']+=1
                    exclusions.append(dict(track=t['track_id'],source=t['source_sha256'],
                        endpoint=seq[sl][-1]['frame'],reason='unknown_endpoint' if seq[sl][-1]['label']==-100
                        else 'manual_support' if not data else 'prediction_support',
                        prediction_mask=streams[1][1][sl].tolist()))
    samples=[]
    for items in candidates.values():
        rng.shuffle(items)
        samples.extend(select(items,counts))
    if not samples:
        raise ValueError('no reviewed pairs')
    pack=dict(label_mode='endpoint_v3',feature_profile=base.MOTION_PROFILE,feature_dim=32,window=window,
              features=torch.cat([s[3] for s in samples]),mask=torch.stack([s[4] for s in samples]),
              frame_y=torch.cat([s[5] for s in samples]),labels=torch.tensor([s[6] for s in samples]),
              lengths=torch.full((len(samples),),window),splits=['train']*len(samples),
              groups=[s[0]['canonical_group'] for s in samples],views=[s[0]['view'] for s in samples],
              track_ids=[s[0]['track_id'] for s in samples],source_sha256=[s[0]['source_sha256'] for s in samples],
              frame_ids=[s[1] for s in samples],sample_kind=[('manual','prediction','perturbation')[s[2]] for s in samples],
              coverage=dict(counts),excluded_windows=exclusions,pair_preflight=dict(group_fold=owners,clocks=clocks,
                  decoder='sequential_v1',opencv=str(cv2.__version__),
                  code={Path(p).name:base.sha(p) for p in (__file__,base.__file__,guard.__file__)}))
    base._dense_payload(pack)
    return pack
