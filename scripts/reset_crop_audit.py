"""Measure potential non-target intrusion for the 2 actual video encoder crop sizes."""
import json,cv2
from collections import Counter
from reset_competition import ROOT,load,digest,batch_files

def fraction(box,other,w,h,scale):
    x,y,r,b=box
    cx,cy=(x+r)*w/2,(y+b)*h/2
    radius=max(24.,max((r-x)*w,(b-y)*h)*scale)/2
    l,t,u,v=other
    dx=max(0,min(cx+radius,u*w)-max(cx-radius,l*w))
    dy=max(0,min(cy+radius,v*h)-max(cy-radius,t*h))
    return dx*dy/((u-l)*w*(v-t)*h)

def main():
    base=ROOT/'annotation'
    dest=ROOT/'registry/reset_crop_audit'
    dest.mkdir(exist_ok=True)
    rows=[]
    for p in sorted((base/'reset_competition').glob('[0-9]*.json')):
        windows=load(p)
        if not windows:continue
        people=load(base/'reset_people'/p.name)
        tracks=load(base/'reset_tracks'/p.name)
        if tracks['review_sha256']!=digest(base/'reset_people'/p.name):raise ValueError(p)
        path,=batch_files(ROOT/'acquisition',p.stem+'.mp4')
        cap=cv2.VideoCapture(str(path))
        w,h=cap.get(3),cap.get(4)
        cap.release()
        if min(w,h)<=0:raise ValueError(path)
        for win in windows:
            seg={str(f):(a,b) for f,a,b in tracks['segments'][win['segment']]}
            values={'wide':[],'tight':[]}
            for f in map(str,win['frames']):
                t,d=people['teacher'][f],people['detector'][f]
                (i,j),=[(i,j) for i,j in people['pairs'][f] if (t[i],d[j])==seg[f]]
                others=t[:i]+t[i+1:]+d[:j]+d[j+1:]
                for key,scale in [('wide',2.2),('tight',1.65)]:
                    values[key].append(max((fraction(x,y,w,h,scale) for x in seg[f] for y in others),default=0))
            rows.append(dict(video=p.stem,source=tracks['source'],segment=win['segment'],frames=win['frames'],
                        previous=win['action'],fractions=values,approved=False))
    summary={k:dict(windows=len(group),wide_touch=sum(any(x['fractions']['wide']) for x in group),
                    tight_touch=sum(any(x['fractions']['tight']) for x in group),
                    wide_only=sum(any(x['fractions']['wide']) and not any(x['fractions']['tight']) for x in group))
             for k in sorted({r['previous'] for r in rows}) if (group:=[r for r in rows if r['previous']==k])}
    (dest/'windows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':main()
