"""Generate independent, label-free observations. Run from the rewrite root."""
import argparse
import json
import time
from pathlib import Path
import gc
import sys
import hashlib
import shutil
import torch
from prepare_dual import O,V,sha,read
from drone_rescue.inference.joint import JointScorer
from scripts.run_joint_video import read_manifest


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def model_ref(path):
    return dict(path=path.as_posix(),sha256=sha(path))


def build():
    motion=read(V/'cooperative_v1216.json')
    old=read('configs/cooperative_replay.json')
    video=read(V/'cooperative_v1216_video.json')
    cfg=dict(schema_version=2,architecture='independent_motion_video',diagnostic_only=True,
             policy=dict(yellow=.60,solo=.85,fast=.80,weight=.70,votes=8),sample_hz=10)
    cfg['motion']=dict(detector=motion['detector'],temporal=model_ref(O/'surface.pth'),
        aerial=model_ref(O/'aerial.pth'),review=old['review_weights'],pose=motion['pose_weights'],
        vessel=video['vessel_weights'])
    cfg['semantic']=dict(detector=motion['review_weights'],temporal=model_ref(O/'shared.pth'),
        backbones={n:sha(Path(torch.hub.get_dir())/'checkpoints'/n) for n in
        ('swin3d_t-7615ae03.pth','r2plus1d_18-91a641e6.pth')})
    return cfg


def verify(cfg,branch):
    if (cfg.get('schema_version') not in (2,3,10)
            or (cfg.get('architecture'),cfg.get('sample_hz'))!=('independent_motion_video',10)):
        raise ValueError('unsupported model contract')
    refs=cfg[branch]
    fields={'detector','temporal','aerial','review','pose','vessel'} if branch=='motion' else {'detector','temporal','backbones'}
    if branch=='motion' and cfg.get('schema_version')==10 and 'normality' in refs:
        fields=fields|{'normality'}
    if set(refs)!=fields:
        raise ValueError('weight inventory mismatch')
    for k,w in refs.items():
        if k=='backbones':
            if set(w)!={'swin3d_t-7615ae03.pth','r2plus1d_18-91a641e6.pth'} or any(
                sha(Path(torch.hub.get_dir())/'checkpoints'/n)!=h for n,h in w.items()):
                raise ValueError('changed backbone')
        elif sha(w['path'])!=w['sha256']:
            raise ValueError('changed '+k)
    return {k:Path(t['path']) for k,t in refs.items() if k!='backbones'}


def extract(cfg,branch,items,device='cuda:0',*,stage=None,save=None):
    p=verify(cfg,branch)
    motion=branch=='motion'
    start=time.monotonic()
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    model=JointScorer(p['detector'],p['temporal'],device=device,confidence=.18,
        tracking_confidence=.06,cooperative=True,imgsz=640,tiled=True,tile_grid=2,
        aerial_weights=p.get('aerial'),review_weights=p.get('review'),pose_weights=p.get('pose'),
        normality_weights=p.get('normality') if motion else None,
        review_scale=3 if motion else None,temporal_weight=.85 if motion else None,
        vessel_weights=p.get('vessel'))
    if model.use_video_clip==motion or (motion and not model.use_motion):
        raise ValueError('incorrect architecture')
    model.context_only=True
    if motion and stage and cfg.get('features')=='motion32_mask_v3_seams':
        model.guard_seams=True
    if motion and stage and cfg.get('features')=='motion32_mask_v3_anchor':
        if cfg.get('diagnostic_only') is not True:
            raise ValueError('anchored flow requires a diagnostic configuration')
        model.anchored_flow=True
    if stage:
        model.tracking_stage=stage
    rows=[]
    for i,row in enumerate(items):
        if shutil.disk_usage('.').free<25*1024**3:
            raise RuntimeError('disk reserve')
        result=model.score_video(Path(row['video']),start_frame=row['start_frame'],end_frame=row['end_frame'],
            sample_hz=10,max_age=14,batch_size=4,include_boxes=True)
        rows.append(dict(**row,fps=result['fps'],frame_count=result['frame_count'],evidence=result['evidence']))
        if 'camera_shifts' in result:
            rows[-1]['camera_shifts'] = result['camera_shifts']
        if stage:
            rows[-1]['tracking']=model.trace_tracking
            if save:
                save(i,rows[-1])
        print(branch,i,len(result['evidence']),flush=True)
    return dict(rows=rows,seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(device)
                if device.startswith('cuda') else None)


def inputs(rows):
    return [dict(video=str(r['video']),video_sha256=r['video_sha256'],start_frame=r.get('start_frame',0),
                 end_frame=r.get('end_frame')) for r in rows]


def cache(cfg,branch,items,dest,device='cuda:0'):
    sources=[Path(__file__),*sorted(Path('src/drone_rescue').rglob('*.py'))]
    key=digest([cfg[branch],items,device,[sha(p) for p in sources if p.name!='dual.py']])
    if dest.exists():
        data=read(dest)
        verify(cfg,branch)
        if data['key']!=key or data['checksum']!=digest(data['rows']):
            raise ValueError('stale or damaged cache')
        return data
    data=extract(cfg,branch,items,device)
    data.update(key=key,checksum=digest(data['rows']),weights=digest(cfg[branch]))
    with dest.open('x') as f:
        json.dump(data,f,allow_nan=False)
    return data


if __name__=='__main__':
    cfg=build()
    target=Path('configs/dual_v2.json')
    if target.exists() and read(target)!=cfg:
        raise ValueError('configuration already exists')
    target.write_text(json.dumps(cfg,indent=2))
    items=inputs(read_manifest(Path('outputs/joint/maritime-waterborne-rescue-diagnostic.json'),graded=True))
    for branch in ('motion','semantic'):
        cache(cfg,branch,items,O/(branch+'.jsonl.cache'))
        gc.collect()
        torch.cuda.empty_cache()
