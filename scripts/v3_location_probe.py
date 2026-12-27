"""Controlled probe: translate entire visible trajectories vertically, holding motion and appearance fixed."""
from pathlib import Path
from itertools import groupby
from collections import defaultdict,Counter
import cv2
import torch
from v3_motion_order import reconstruct,heads,load_tcn_checkpoint,read,CFG,O,sha,dump
from v3_decisions import labelled,interpolate_box,iou
from drone_rescue.inference.cooperation import route_heads
from dual_infer import digest

OUT=O/'evaluation/location_probe'


def shift(x,m,dy):
    changed=x.clone()
    changed[:,:,30][m]+=dy
    return changed


def tags(row,truth):
    history=defaultdict(list)
    for t in row['tracking']:
        for tr in t['tracks']:
            history[tr['track']].append((t['frame'],tr['box']))
    for e in row['evidence']:
        f=e['frame']
        boxes=[b for j,b in history[e['track']] if j<=f][-e['valid_steps']:]
        if len(boxes)!=e['valid_steps'] or boxes[-1]!=e['box']:raise ValueError('window mismatch')
        aligned=[i for i,((a,b),targets) in enumerate(zip(truth['events'],truth['event_targets'],strict=True))
                 if a<=f<b and iou(e['box'],interpolate_box(targets,f))>=.30]
        yield dict(frame=f,track=e['track'],events=aligned,verified=e['verified'],
                   interior=min(b[1] for b in boxes)>=.10 and max(b[3] for b in boxes)<=.90)


def summarize(rows):
    if not rows:return dict(n=0)
    diffs=torch.tensor([r['down']-r['up'] for r in rows])
    return dict(n=len(rows),mean=float(diffs.mean()),absolute_mean=float(diffs.abs().mean()),
                p90=float(diffs.abs().quantile(.9)),maximum=float(diffs.abs().max()),
                crosses_yellow=sum((r['up']>=.60)!=(r['down']>=.60) for r in rows),
                crosses_solo=sum((r['up']>=.85)!=(r['down']>=.85) for r in rows))


def scale_pixels(x,m,factor):
    changed=x.clone()
    size=torch.expm1(x[:,:,1][m]*8)
    changed[:,:,1][m]=torch.log1p(size*factor).clamp_max(8)/8
    return changed


def run(pixel_scale=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    cfg=read(CFG)
    path=O/'tracking/E19/motion.json'
    data=read(path)
    if (sha(path)!=read(O/'evaluation/E26/report.json')['checksum']['motion']
        or digest(data['rows'])!=data['checksum']):raise ValueError('wrong motion cache')
    labels=read('outputs/joint/maritime-waterborne-rescue-diagnostic.json')
    for r,l in zip(data['rows'],labels,strict=True):l['video_sha256']=r['video_sha256']
    clips=labelled(data,labels)
    inputs=[]
    rows=[]
    for i,(r,t) in enumerate(zip(data['rows'],clips,strict=True)):
        inputs.extend(reconstruct(r))
        rows.extend(dict(clip=i,**x) for x in tags(r,t))
        print(i,len(inputs),flush=True)
    x,m=map(torch.stack,zip(*inputs))
    if pixel_scale:
        for tag,values,valid in zip(rows,x,m,strict=True):
            sizes=torch.expm1(8*values[valid,1])
            tag['eligible']=bool(sizes.min()>=4 and values[valid,1].max()<1.)
    evidence=[e for r in clips for e in r['evidence']]
    batches=[len(list(b)) for r in clips for _,b in groupby(r['evidence'],key=lambda e:e['frame'])]
    device=data['device']
    x,m=x.to(device),m.to(device)
    errors={}
    scores={}
    for k,name in [('temporal','surface'),('aerial','aerial')]:
        ref=cfg['motion'][k]
        if sha(ref['path'])!=ref['sha256']:raise ValueError('weight mismatch')
        model,meta=load_tcn_checkpoint(ref['path'],device)
        def forward(values):
            return torch.cat([heads(model,meta['temperature'],u,v) for u,v in
                              zip(values.split(batches),m.split(batches),strict=True)]).cpu()
        raw=forward(x)
        errors[name]=float((raw-torch.tensor([e[name] for e in evidence])).abs().max())
        if pixel_scale:
            scores[name]={'up':forward(scale_pixels(x,m,.5)).tolist(),'down':raw.tolist()}
        else:
            scores[name]={arm:forward(shift(x,m,dy)).tolist()
                          for arm,dy in [('up',-.10),('down',.10)]}
    print('control',errors,flush=True)
    if max(errors.values())>1e-4:raise ValueError('control drift')
    include='eligible' if pixel_scale else 'interior'
    for j,(e,t) in enumerate(zip(evidence,rows,strict=True)):
        if not t[include]:continue
        for arm in ('up','down'):
            window,last=route_heads(e['box'],scores['surface'][arm][j],scores['aerial'][arm][j])
            t[arm]=.65*window+.35*last-.10*abs(window-last)
    subset=[r for r in rows if r[include]]
    result=dict(diagnostic_only=True,approved_frames=0,blind=0,selected=False,code=sha(__file__),cache=sha(path),
                config=sha(CFG),device=device,error=errors,observations=len(rows),eligible=summarize(subset),
                variable='half_pixel_size_vs_original' if pixel_scale else 'vertical_position_minus_plus_0.10',
                aligned=summarize([r for r in subset if r['events']]),rows=subset,
                clips=[summarize([r for r in subset if r['clip']==i]) for i in range(len(clips))])
    print(result['eligible'],result['aligned'])
    dump(OUT/('pixel_size.json' if pixel_scale else 'vertical.json'),result)


if __name__=='__main__':
    import sys
    run('--pixel-size' in sys.argv)
