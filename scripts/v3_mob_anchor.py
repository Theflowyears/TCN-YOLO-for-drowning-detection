"""Paired flow-coordinate ablation. No deployment or training on MOBDrone answers."""
from collections import defaultdict
import time
import cv2
import torch
from v3_mob_shift import CFG,read,sha,V,OUT,heads,load_tcn_checkpoint,dump
from v3_mob_ssl import D
from drone_rescue.temporal.anchored import PROFILE,anchored_descriptor
from drone_rescue.temporal.motion import motion_descriptor,motion_patch

CACHE=V/'paired/mob_anchor_seq'


def calculate(cap,w):
    start=w['frames'][0]
    cursor=round(cap.get(1))
    if cursor>start:raise ValueError('non-monotone windows')
    for _ in range(cursor,start):
        if not cap.grab():raise ValueError('truncated before window')
    old={}
    previous=None
    result={}
    for j,(f,t) in enumerate(zip(w['frames'],w['times'],strict=True)):
        if j:
            for _ in range(w['frames'][j-1]+1,f):
                if not cap.grab():raise ValueError('truncated')
        ok,im=cap.read()
        if not ok or abs(cap.get(1)-1-f)>.1 or abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-t)>1e-5:
            raise ValueError('unaligned frame')
        gap=3. if not j else (t-w['times'][j-1])*30
        for name,boxes,ref in [('manual',w['boxes'],w['manual']),('prediction',w['K5']['boxes'],w['K5']['x'])]:
            b=boxes[j]
            patch=motion_patch(im,b)
            base=torch.from_numpy(motion_descriptor(patch,old.get(name),gap))
            torch.testing.assert_close(base,ref[j,:24],rtol=0,atol=1e-5)
            old[name]=patch
            flow=torch.from_numpy(anchored_descriptor(im,b,previous,gap))
            torch.testing.assert_close(flow[:8],base[:8],rtol=0,atol=0)
            if j==0:result[name]=ref.clone()
            result[name][j,8:24]=flow[8:24]
        previous=im
    return dict(first=start,gt=w['manual'],det=w['K5']['x'],**result)


def collect():
    cv2.setNumThreads(1)
    CACHE.mkdir(parents=True,exist_ok=True)
    deps={p:sha(p) for p in (__file__,'src/drone_rescue/temporal/motion.py','src/drone_rescue/temporal/anchored.py')}
    finished=set()
    samples=[]
    last=time.monotonic()
    while len(finished)<40:
        report=read(OUT/'report.json')
        for row in report['rows']:
            clip=row['clip']
            if clip in finished:continue
            source=OUT/(clip+'.pt')
            if sha(source)!=row['sha256']:raise ValueError('changed pairs')
            pack=torch.load(source,weights_only=True)
            ws=[w for w in pack['windows'] if w['K5']['reason']=='paired' and w['K5']['mask'].all()]
            if ws:
                key=dict(source=row['sha256'],profile=PROFILE,deps=deps)
                path=CACHE/(clip+'.pt')
                if not path.exists():
                    raw=D/(clip+'.mp4')
                    if sha(raw)!=pack['key']['source']:raise ValueError('changed video')
                    cap=cv2.VideoCapture(str(raw),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
                    try:inputs=[calculate(cap,w) for w in ws]
                    finally:cap.release()
                    torch.save(dict(diagnostic_only=True,key=key,inputs=inputs),path.with_suffix('.tmp'))
                    path.with_suffix('.tmp').rename(path)
                data=torch.load(path,weights_only=True)
                if data['key']!=key or [r['first'] for r in data['inputs']]!=[w['frames'][0] for w in ws]:
                    raise ValueError('stale anchored inputs')
                samples.extend(dict(r,clip=clip) for r in data['inputs'])
            finished.add(clip)
            last=time.monotonic()
            print(clip,len(ws),len(samples),flush=True)
        if len(finished)<40:
            if time.monotonic()-last>900:raise ValueError('partial input')
            time.sleep(10)
    return samples


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    samples=collect()
    ref=read(CFG)['motion']['aerial']
    if sha(ref['path'])!=ref['sha256']:raise ValueError('changed aerial model')
    net,meta=load_tcn_checkpoint(ref['path'],'cpu')
    xs={k:torch.stack([w[k] for w in samples]) for k in ('gt','det','manual','prediction')}
    m=torch.ones(len(samples),16,dtype=torch.bool)
    ps={k:heads(net,meta['temperature'],x,m) for k,x in xs.items()}
    if not all(torch.isfinite(x).all() for x in ps.values()):raise ValueError('invalid risk')
    arms={}
    for name,a,b in [('original','gt','det'),('anchored','manual','prediction')]:
        delta=(ps[a]-ps[b]).abs()
        arms[name]=dict(mean=delta.mean(0).tolist(),p95=torch.quantile(delta,.95,dim=0).tolist(),
            crossings=((ps[a]>=.60)!=(ps[b]>=.60)).sum(0).tolist(),
            paired_flow_mae=float((xs[a][:,1:,8:22]-xs[b][:,1:,8:22]).abs().mean()),
            reference_inner_motion=float(xs[a][:,1:,8].mean()),reference_risk_std=ps[a].std(0).tolist(),
            by_clip={c:delta[[i for i,s in enumerate(samples) if s['clip']==c]].mean(0).tolist()
                     for c in sorted({w['clip'] for w in samples})})
        print(name,{k:v for k,v in arms[name].items() if k!='by_clip'})
    dump(V/'reports/mob_anchor.json',dict(diagnostic_only=True,approved_frames=0,blind=0,code=sha(__file__),
         profile=PROFILE,source=sha(OUT/'report.json'),model=ref['sha256'],windows=len(samples),arms=arms,
         limitation='Sensitivity on complete aligned K5 clips. No event or action labels. No deployment.',
         rows=[dict(clip=s['clip'],first=s['first'],scores={k:v[i].tolist() for k,v in ps.items()})
               for i,s in enumerate(samples)]))


if __name__=='__main__':main()
