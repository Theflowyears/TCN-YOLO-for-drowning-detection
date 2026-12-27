"""Check competing people and decoded samples for Commons tracklets. Quarantine only."""
from collections import Counter
import json,sys,cv2
from reset_crop_audit import fraction
from reset_semantic_candidates import decode,sha,read,ROOT

def audit(batch):
    if batch not in ('track6','role7','role8','role9'):raise ValueError(batch)
    ann=ROOT/'annotation'/batch
    folder=ROOT/'registry'/('anchored_'+batch)
    rows=list(map(json.loads,(folder/'windows.jsonl').read_text().splitlines()))
    water=read(folder/'water.json')['windows']
    result=[]
    for m in read(ROOT/'acquisition'/batch/'manifest.json'):
        if m.get('status')=='blocked':continue
        uid=m['uid']
        path=ROOT.parents[2]/m['path']
        if m['blind'] or sha(path)!=m['sha256']:raise ValueError(path)
        data=read(ann/(uid+'.json'))
        jobs=[(i,r) for i,r in enumerate(rows) if r['video']==uid]
        if not jobs:continue
        cap=cv2.VideoCapture(str(path))
        w,h=cap.get(3),cap.get(4)
        cap.release()
        frames={x['frame'] for i,r in jobs for x in r['observations']}
        pixels=decode(path,frames)
        for i,r in jobs:
            if r['source']!=m['sha256'] or r['evidence']!=sha(ann/(uid+'.json')):raise ValueError(uid)
            ctx,=[a['context'] for a in water if a['window']==i and a['uid']==uid]
            evidence=[]
            for x in r['observations']:
                f=x['frame']
                ts,px=pixels[f]
                if abs(ts-x['pts'])>1e-5:raise ValueError(f)
                boxes=[x['box']]
                others=[]
                for k in ('teacher','detector'):
                    candidates=list(data[k][str(f)])
                    selected=x['box'] if k==r['branch'] else x['partner']
                    if selected is not None:
                        candidates.remove(selected)
                        if k!=r['branch']:boxes.append(selected)
                    others.extend(candidates)
                cover=[max((fraction(a,b,w,h,s) for a in boxes for b in others),default=0) for s in (2.2,1.65)]
                evidence.append(dict(frame=f,pts=ts,pixel=px,wide=cover[0],tight=cover[1]))
            issues=[]
            if ctx!='consistent_water':issues.append(ctx)
            if any(x['wide'] for x in evidence):issues.append('possible_neighbour')
            result.append(dict(window=i,uid=uid,source=r['source'],context=m.get('context'),issues=issues,
                               observations=evidence,role=None,approved=False))
    freq=Counter(x['pixel'] for r in result for x in r['observations'])
    for r in result:
        if any(freq[x['pixel']]>1 for x in r['observations']):r['issues'].append('repeated_pixels')
    if len(rows)!=len(result):raise ValueError('missing rows')
    (folder/'competition.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result))
    print(batch,len(rows),Counter(k for r in result for k in r['issues']),[r['uid'] for r in result if not r['issues']])
if __name__=='__main__':
    for b in sys.argv[1:]:audit(b)
