"""Frozen aerial TCN sensitivity to matched box changes on fully observed windows.
Average marginal changes in absolute prediction drift over all six replacement orders.
Hybrid channels are diagnostics only, never training samples or classification evidence.
"""
from itertools import permutations
from collections import Counter
import torch
from v3_mob_shift import checked_windows,heads,read,sha,CFG,V,OUT,dump,load_tcn_checkpoint,STAGES

CHANNELS={'appearance':(0,8),'local_flow':(8,24),'box_motion':(24,32)}


def marginal(errors):
    parts={k:torch.zeros_like(errors[0]) for k in CHANNELS}
    for order in permutations(range(3)):
        before=0
        for j in order:
            after=before|(1<<j)
            parts[list(CHANNELS)[j]]+=(errors[after]-errors[before])/6
            before=after
    torch.testing.assert_close(sum(parts.values()),errors[7]-errors[0],atol=1e-6,rtol=0)
    return parts


def describe(t):
    return dict(window=float(t[:,0].mean()),last=float(t[:,1].mean()))


@torch.inference_mode()
def attribute(windows,stage,model,temp):
    selected=[w for w in windows if w[stage]['reason']=='paired' and w[stage]['mask'].all()]
    if not selected:raise ValueError('no complete pairs')
    x=torch.stack([w['manual'] for w in selected])
    y=torch.stack([w[stage]['x'] for w in selected])
    mask=torch.ones(x.shape[:2],dtype=torch.bool)
    if not torch.equal(x[...,31],y[...,31]):raise ValueError('different sample clocks')
    scores=[]
    for subset in range(8):
        mixed=x.clone()
        for j,(start,end) in enumerate(CHANNELS.values()):
            if subset&(1<<j):mixed[...,start:end]=y[...,start:end]
        scores.append(heads(model,temp,mixed,mask))
    scores=torch.stack(scores)
    if not torch.isfinite(scores).all():raise ValueError('invalid output')
    delta=(scores-scores[0]).abs()
    parts=marginal(delta)
    by_clip={}
    for clip in sorted({w['clip'] for w in selected}):
        idx=[i for i,w in enumerate(selected) if w['clip']==clip]
        by_clip[clip]=dict(n=len(idx),total=describe(delta[7,idx]),
                           contributions={k:describe(v[idx]) for k,v in parts.items()})
    return dict(pairs=len(selected),clips=len(by_clip),total=describe(delta[7]),
                contributions={k:describe(v) for k,v in parts.items()},
                isolated={k:describe(delta[1<<j]) for j,k in enumerate(CHANNELS)},
                by_clip=by_clip,rows=[dict(clip=w['clip'],first=w['frames'][0],track=w['track'],
                    scores=scores[:,i].tolist()) for i,w in enumerate(selected)])


def main():
    torch.set_num_threads(2)
    windows=checked_windows()
    ref=read(CFG)['motion']['aerial']
    if sha(ref['path'])!=ref['sha256']:raise ValueError('changed frozen model')
    model,meta=load_tcn_checkpoint(ref['path'],'cpu')
    arms={k:attribute(windows,k,model,meta['temperature']) for k in STAGES}
    report=dict(diagnostic_only=True,blind=0,approved_frames=0,source=sha(OUT/'report.json'),model=ref['sha256'],
                code=sha(__file__),channels=CHANNELS,arms=arms,
                limitation='Only complete unambiguous predictions. Drift attribution, not causal or event accuracy.')
    dump(V/'reports/mob_attribution.json',report)
    for k,r in arms.items():print(k,r['pairs'],r['total'],r['contributions'])


if __name__=='__main__':main()
