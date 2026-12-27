"""Render raw frame review strips with two frozen localization boxes, no risk or proposed class."""
from reset_semantic_candidates import ROOT,read,sha,batch_files
from collections import defaultdict
import cv2,numpy as np,json

def lines(p):return [json.loads(s) for s in p.read_text().splitlines()]
def jobs():
    reg=ROOT/'registry'
    for b in ('role8','role9'):
        folder=reg/('anchored_'+b)
        ws=lines(folder/'windows.jsonl')
        candidates=lines(folder/'competition.jsonl')
        if b=='role9':candidates=read(folder/'shot_audit.json')['rows']
        for c in candidates:
            if c.get('issues') or c.get('hold'):continue
            w=ws[c['window']]
            p,=(ROOT/'acquisition'/b).glob(w['video']+'.*')
            yield p,w['source'],[(o['frame'],o['box'],o['partner']) for o in w['observations']]
    keep={(r['source'],tuple(r['frames'])) for r in lines(reg/'reset_role_context/windows.jsonl') if not r['issues']}
    for r in lines(reg/'reset_semantic_candidates/windows.jsonl'):
        if (r['source'],tuple(r['frames'])) not in keep:continue
        p,=batch_files(ROOT/'acquisition',r['video']+'.mp4')
        yield p,r['source'],[(f,*box) for f,box in zip(r['frames'],r['boxes'],strict=True)]
def main():
    out=ROOT/'annotation/reset_strips'
    out.mkdir(exist_ok=True)
    registry=[]
    files=defaultdict(list)
    for p,h,seq in jobs():files[p,h].append(seq)
    for (p,h),seqs in files.items():
        if sha(p)!=h:raise ValueError(p)
        req={s[j][0]:s[j][1:] for s in seqs for j in (0,7,15)}
        images={}
        cap=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
        for i in range(max(req)+1):
            if not cap.grab():raise ValueError(p)
            if i not in req:continue
            ok,im=cap.retrieve()
            if not ok:raise ValueError(i)
            frame=cv2.resize(im,(320,180),interpolation=cv2.INTER_AREA)
            for box,color in zip(req[i],[(0,255,255),(255,255,0)]):
                if box is None:continue
                x,y,r,b=np.rint(np.array(box)*[320,180,320,180]).astype(int)
                cv2.rectangle(frame,(x,y),(r,b),color,1)
            cv2.putText(frame,str(i),(5,17),0,.48,(0,255,255),1)
            images[i]=frame
        cap.release()
        for k in range(0,len(seqs),5):
            strips=[]
            for seq in sorted(seqs)[k:k+5]:
                strips.append(np.hstack([images[seq[j][0]] for j in (0,7,15)]))
                registry.append(dict(source=h,video=p.stem,frames=[a[0] for a in seq],page=k//5,row=len(strips),approved=False))
            if not cv2.imwrite(str(out/f'{p.stem}_{k//5}.jpg'),np.vstack(strips)):raise ValueError(p)
        print(p.stem,len(seqs),flush=True)
    (out/'index.json').write_text(json.dumps(registry,indent=2))
if __name__=='__main__':main()
