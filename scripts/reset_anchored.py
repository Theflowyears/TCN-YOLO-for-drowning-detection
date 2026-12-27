"""Audit single-detector continuous chains bracketed by independent localization.
Keep all missing observations masked. No interpolation or label assignment.
"""
import json
from collections import Counter
from reset_tracks import ROOT,iou
from reset_people import sha,save

def anchored(r,branch):
    other='detector' if branch=='teacher' else 'teacher'
    swap=branch=='detector'
    live=[]
    for f,boxes in r[branch].items():
        anchors={b:a for a,b in r['pairs'][f]} if swap else dict(r['pairs'][f])
        t=r['times'][f]
        links=[(i,j) for i,c in enumerate(live) for j,box in enumerate(boxes)
               if 0<t-c[-1]['pts']<=.15 and iou(c[-1]['box'],box)>=.30]
        unique={j:i for i,j in links if sum(a==i or b==j for a,b in links)==1}
        ongoing=[]
        for j,box in enumerate(boxes):
            c=live[unique[j]] if j in unique else []
            partner=r[other][f][anchors[j]] if j in anchors else None
            if partner is None and any(iou(box,b)>=.30 for b in r[other][f]):continue
            if c and t-next(x['pts'] for x in reversed(c) if x['partner'] is not None)>.400001:c=[]
            if not c and partner is None:continue
            if partner is not None and c:
                prev=next(x['partner'] for x in reversed(c) if x['partner'] is not None)
                if iou(prev,partner)<.30:c=[]
            seq=c+[dict(frame=int(f),pts=t,box=box,partner=partner)]
            if len(seq)==16:
                if partner is not None and sum(x['partner'] is not None for x in seq)>=3:yield seq
                seq=seq[1:]
                while seq and seq[0]['partner'] is None:seq=seq[1:]
            if seq:ongoing.append(seq)
        live=ongoing

def main(batch):
    d=ROOT/'annotation'/batch
    dest=ROOT/'registry'/('anchored_'+batch)
    dest.mkdir(exist_ok=True)
    read=lambda p:json.loads(p.read_text())
    hold={x[k] for x in read(d/'overlap.json')['matches'] for k in ('uid','other')}
    rows=[]
    used=set()
    totals={}
    for m in read(ROOT/'acquisition'/batch/'manifest.json'):
        if m.get('status')=='blocked':continue
        uid=m['uid']
        path=d/(uid+'.json')
        r=read(path)
        h=m['sha256']
        if r['stats']['source_sha256']!=h or m['blind'] or r['training'] or r['times']!=read(d/(uid+'_clock.json'))['times']:raise ValueError(uid)
        if h in hold:
            totals[uid]='overlap'
            continue
        candidates=[(b,s) for b in ['detector','teacher'] for s in anchored(r,b)]
        counts=Counter()
        for b,s in sorted(candidates,key=lambda v:-sum(x['partner'] is not None for x in v[1])):
            ff={(h,x['frame']) for x in s}
            if used & ff:continue
            if len(ff)!=16:raise ValueError('clock')
            used.update(ff)
            counts[b]+=1
            rows.append(dict(source=h,video=uid,evidence=sha(path),branch=b,observations=s,
                             paired_mask=[x['partner'] is not None for x in s],approved=False,role=None))
        totals[uid]=dict(counts)
    (dest/'windows.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    report=dict(counts=totals,windows=len(rows),unique_frames=len(used),approved=0,
                pending='context, identity, cross-library deduplication and split audit')
    save(dest/'summary.json',report)
    print(report)

if __name__=='__main__':
    import sys
    for b in sys.argv[1:]:
        if b not in ('track6','role7','role8','role9'):raise ValueError(b)
        main(b)
