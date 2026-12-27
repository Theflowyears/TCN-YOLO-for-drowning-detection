"""Compare frozen aerial motion evidence on the same person and clock. No action labels."""
from collections import Counter, defaultdict
import torch
from v3_mob_pairs import OUT, DEST, STAGES, PIN, sha, read, V, totals, usable
from v3_motion_order import heads, CFG, load_tcn_checkpoint
from v3_sources import dump


def checked_windows(require_all=True):
    report=read(OUT/'report.json')
    detections=read(DEST/'report.json')
    raw={r['clip']:r['digest'] for r in detections['rows']}
    if report['detector']!=PIN or detections['model']!=PIN:
        raise ValueError('wrong detector')
    seen=set()
    windows=[]
    for row in report['rows']:
        file=OUT/(row['clip']+'.pt')
        if sha(file)!=row['sha256']:raise ValueError('changed tracks')
        data=torch.load(file,weights_only=True)
        key=data['key']
        source=row['source']
        if (not data['diagnostic_only'] or key['source']!=source or key['model']!=PIN or
                key['detections']!=raw[row['clip']] or sha(DEST/(row['clip']+'.json'))!=key['detections']
                or any(sha(p)!=h for p,h in key['dependencies'].items())):
            raise ValueError('stale source')
        if row['counts']!=totals(data['windows']):raise ValueError('stale counts')
        for w in data['windows']:
            if len(w['frames'])!=16 or len(w['raw'])!=16:raise ValueError('missing observation')
            for f in w['frames']:
                if (source,f) in seen:raise ValueError('duplicate frame')
                seen.add((source,f))
            for stage in STAGES:
                pair=w[stage]
                if pair['reason']=='paired':
                    if (usable(pair['tracks'],w['times'])!='paired' or
                        pair['mask'].tolist()!=[t is not None for t in pair['tracks']] or
                        not torch.isfinite(pair['x']).all() or pair['x'][~pair['mask']].count_nonzero()):
                        raise ValueError('bad paired input')
            windows.append(dict(w,clip=row['clip']))
    if totals(windows)!=report['counts']:raise ValueError('inconsistent coverage')
    if require_all and (len(report['rows'])!=40 or len(seen)!=17472 or len(raw)!=40):
        raise ValueError('partial MOBDrone coverage')
    return windows


def failure(w,stage):
    r=w[stage]
    if r['reason']!='missed':return r['reason']
    if not any(w['raw']):return 'no_overlap'
    if max(w['raw'])<.18:return 'weak_only'
    return 'unassigned_or_ambiguous'


def pack_online(x,m):
    """Move leading empty slots to the right, retaining internal holes."""
    z=torch.zeros_like(x)
    active=torch.zeros_like(m)
    for i,mask in enumerate(m):
        first=int(mask.nonzero()[0])
        z[i,:len(mask)-first]=x[i,first:]
        active[i,:len(mask)-first]=mask[first:]
    return z,active


@torch.inference_mode()
def analyze(model,temp,windows,stage):
    counts=Counter(failure(w,stage) for w in windows)
    pairs=[w for w in windows if w[stage]['reason']=='paired']
    if not pairs:return dict(reasons=counts)
    manual=torch.stack([w['manual'] for w in pairs])
    x=torch.stack([w[stage]['x'] for w in pairs])
    mask=torch.stack([w[stage]['mask'] for w in pairs])
    reference=heads(model,temp,manual,torch.ones_like(mask))
    prediction=heads(model,temp,x,mask)
    online=heads(model,temp,*pack_online(x,mask))
    err=float((online-prediction).abs().max())
    if not torch.isfinite(reference+prediction+online).all() or err>1e-4:
        raise ValueError('online clock error')
    delta=(reference-prediction).abs()
    def group(index):
        if not index.any():return None
        values=delta[index]
        return dict(n=len(values),mean=values.mean(0).tolist(),p95=torch.quantile(values,.95,dim=0).tolist(),
                    crossings=((prediction[index]>=.60)!=(reference[index]>=.60)).sum(0).tolist())
    differences=[]
    for i,w in enumerate(pairs):
        differences.append(dict(clip=w['clip'],track=w['track'],first=w['frames'][0],last=w['frames'][-1],
               valid=int(mask[i].sum()),manual=reference[i].tolist(),prediction=prediction[i].tolist()))
    return dict(reasons=counts,clock_error=err,full=group(mask.all(1)),gaps=group(~mask.all(1)),
                all_pairs=group(mask.any(1)),rows=differences)


def run():
    torch.set_num_threads(2)
    windows=checked_windows()
    ref=read(CFG)['motion']['aerial']
    if sha(ref['path'])!=ref['sha256']:raise ValueError('aerial model changed')
    model,meta=load_tcn_checkpoint(ref['path'],'cpu')
    scores={s:analyze(model,meta['temperature'],windows,s) for s in STAGES}
    sizes=defaultdict(list)
    for w in windows:
        height=sorted(b[3]-b[1] for b in w['boxes'])[8]
        sizes['under_3pct' if height<.03 else '3_to_8pct' if height<.08 else 'over_8pct'].append(w)
    report=dict(diagnostic_only=True,approved_frames=0,blind=0,code=sha(__file__),aerial=ref['sha256'],
                input=sha(OUT/'report.json'),head_order=['window','last'],by_size={k:totals(v) for k,v in sizes.items()},
                comparison=Counter(w['K0']['reason']+'->'+w['K5']['reason'] for w in windows),scores=scores,
                limitation='Model sensitivity only. No behavior truth. Cold-start windows. Both heads before alarm policy.')
    dump(V/'reports/mob_shift.json',report)
    for s,r in scores.items():print(s,{k:v for k,v in r.items() if k!='rows'})


if __name__=='__main__':run()
