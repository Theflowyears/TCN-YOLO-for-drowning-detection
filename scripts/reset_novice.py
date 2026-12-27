import json,cv2,numpy as np
from reset_commons_people import ROOT,OUT,MODEL,REVIEW,review,result,save,sha,sample_clock
from reset_anchored import anchored
from v3_split import protected,canonical
from reset_role9_shots import analyze
from reset_tracks import chains

def main():
    uid='1008499'
    src=OUT/'rescue_pool'
    dest=OUT.parent/'annotation/novice'
    dest.mkdir(exist_ok=True)
    read=lambda p:json.loads(p.read_text())
    m=read(src/(uid+'.json'))
    p=ROOT/m['path']
    g,hashes,ids=protected()
    h=m['sha256']
    if (h in hashes or uid in ids or canonical('dvids:'+uid) in g or m['blind'] or not m['rights']
        or m['status']!='pending_review' or sha(p)!=h):raise ValueError('not available')
    shots=analyze(dict(m,approved=False))
    save(dest/'shots.json',shots)
    times,_=sample_clock(p,m['frames'])
    cap=cv2.VideoCapture(str(p))
    frames=[]
    for i in range(m['frames']):
        if not cap.grab():raise ValueError(i)
        if i%60==0:
            ok,img=cap.retrieve()
            if not ok:raise ValueError(i)
            tile=cv2.resize(img,(160,90))
            cv2.putText(tile,str(i),(2,14),0,.4,(0,255,255),1)
            frames.append(tile)
    cap.release()
    while len(frames)%5:frames.append(np.zeros_like(tile))
    cv2.imwrite(str(dest/'overview.jpg'),np.vstack([np.hstack(frames[i:i+5]) for i in range(0,len(frames),5)]))
    print('shots',len(shots['cuts']),'sampled',len(times),flush=True)
    spec=read(ROOT/'configs/dual_v3.json')['motion']['detector']
    models=[(MODEL,REVIEW),(ROOT/spec['path'],spec['sha256'])]
    if any(sha(x)!=y for x,y in models):raise ValueError('weights')
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    a,b=[review(p,set(times),YOLO(str(x))) for x,_ in models]
    r=result(a,b,set(times),h,[v for _,v in models])
    r['times']={str(k):v for k,v in times.items()}
    save(dest/'people.json',r)
    ssl=[json.loads(x) for x in (OUT.parent/'registry/reset_inventory/ssl_sources.jsonl').read_text().splitlines() if h in x]
    reserved={f for s in ssl for f in s['frames']}
    candidates=[]
    for branch in ('teacher','detector'):
        for seq in anchored(r,branch):
            fs=[x['frame'] for x in seq]
            if any(fs[0]<cut<=fs[-1] for cut in shots['cuts']):continue
            candidates.append(dict(branch=branch,observations=seq,ssl_overlap=sorted(reserved.intersection(fs)),role=None,approved=False))
    save(dest/'windows.json',dict(source=h,training=False,candidates=candidates))
    print(r['stats'],len(candidates),len(reserved))
if __name__=='__main__':main()
