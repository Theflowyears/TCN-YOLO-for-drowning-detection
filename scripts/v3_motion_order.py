"""Rebuild training tensors from frozen K5 tracks, compare both TCN heads to online observations."""
from collections import defaultdict
from itertools import groupby
import cv2,torch
from v3_pair import features,motion_patch
from v3_sources import dump
from v3_decisions import read,replay,CFG,O
from run_v3 import sha
from drone_rescue.temporal.tcn import load_tcn_checkpoint


def reconstruct(row):
    if sha(row['video'])!=row['video_sha256']:raise ValueError('changed recording')
    cap=cv2.VideoCapture(row['video'])
    table=defaultdict(dict)
    slots={}
    try:
        if abs(cap.get(5)-row['fps'])>1e-6:raise ValueError('changed fps')
        if row['start_frame'] and not cap.set(1,row['start_frame']):raise ValueError('seek')
        frames={t['frame']:t['tracks'] for t in row['tracking']}
        for f in range(row['frame_count']):
            if not cap.grab():raise ValueError('truncated')
            if f not in frames:continue
            slots[f]=len(slots)
            ok,im=cap.retrieve()
            if not ok:raise ValueError('decode')
            for t in frames[f]:
                patch=motion_patch(im,t['box'])
                if patch is not None:
                    table[t['track']][slots[f]]=(f/row['fps'],t['box'],patch)
    finally:cap.release()
    sequences={}
    for tid,track in table.items():
        first=min(track)
        sequences[tid]=(first,*features([track.get(j) for j in range(first,max(track)+1)]))
    for e in row['evidence']:
        first,x,m=sequences[e['track']]
        stop=slots[e['frame']]-first+1
        start=max(0,stop-16)
        mask=m[start:stop]
        if int(mask.sum())!=e['valid_steps'] or not mask[-1]:raise ValueError('mismatched clock')
        yield torch.nn.functional.pad(x[start:stop],(0,0,0,16-len(mask))),torch.nn.functional.pad(mask,(0,16-len(mask)))


def shuffle_history(x,m,seed):
    # Keep the first valid and current observations fixed. Preserve all gaps and feature values.
    rng=torch.Generator().manual_seed(seed)
    y=x.clone()
    for i,mask in enumerate(m):
        pos=mask.nonzero().flatten()[1:-1]
        y[i,pos]=x[i,pos[torch.randperm(len(pos),generator=rng)]]
    return y


@torch.no_grad()
def heads(model,temp,x,m):
    scores=[]
    for b,mask in zip(x.split(128),m.split(128)):
        w,f=model(b,mask)
        end=(mask.long()*torch.arange(mask.size(1),device=b.device)).amax(1)
        scores.append((torch.stack([w,f[torch.arange(len(b),device=b.device),end]],1)/temp).softmax(-1)[:,:,1])
    return torch.cat(scores)


def describe(a,b):
    d=(a-b).abs()
    return dict(count=len(a),window_mean=float(d[:,0].mean()),step_mean=float(d[:,1].mean()),
                maximum=float(d.max()),window_crossings=int(((a[:,0]>=.5)!=(b[:,0]>=.5)).sum()))


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    cfg=read(CFG)
    src=O/'tracking/E19/motion.json'
    data=read(src)
    replay(cfg,dict(motion=data))
    inputs=[]
    evidence=[]
    batches=[]
    for i,row in enumerate(data['rows']):
        inputs.extend(reconstruct(row))
        evidence.extend(row['evidence'])
        batches.extend(len(list(a)) for _,a in groupby(row['evidence'],key=lambda r:r['frame']))
        print(i,len(inputs),flush=True)
    x,m=map(torch.stack,zip(*inputs))
    usable=m.sum(1)>=8
    result=dict(diagnostic_only=True,clips=len(data['rows']),slots=len(x),code=sha(__file__),input=sha(src),
                limitation='Feature order sensitivity only. No label accuracy, causal inference or alarm threshold selection.')
    for key,name in [('temporal','surface'),('aerial','aerial')]:
        ref=cfg['motion'][key]
        if sha(ref['path'])!=ref['sha256']:raise ValueError('changed specialist')
        device=data['device']
        model,meta=load_tcn_checkpoint(ref['path'],device)
        orig=torch.cat([heads(model,meta['temperature'],s,t)
                        for s,t in zip(x.to(device).split(batches),m.to(device).split(batches))]).cpu()
        diff=(orig-torch.tensor([r[name] for r in evidence])).abs()
        z=x[usable]
        valid=m[usable]
        control=heads(model,meta['temperature'],z.to(device),valid.to(device)).cpu()
        changes=[describe(control,heads(model,meta['temperature'],shuffle_history(z,valid,seed).to(device),valid.to(device)).cpu())
                 for seed in (42,123,2026)]
        result[name]=dict(max_error=float(diff.max()),outside_tolerance=int((diff.amax(1)>1e-4).sum()),
                          worst=evidence[int(diff.amax(1).argmax())]['frame'],shuffled=changes)
        print(name,result[name],flush=True)
    result.update(device=device,feature_code=sha('src/drone_rescue/temporal/motion.py'))
    dump(O/'reports/motion_order_fixed.json',result)
    if any(result[k]['outside_tolerance'] for k in ('surface','aerial')):raise ValueError('offline/online mismatch')


if __name__=='__main__':main()
