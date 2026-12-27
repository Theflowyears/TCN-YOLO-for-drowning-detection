"""Audit water-context tracklets for competing persons inside each actual crop. No role labels."""
from reset_batches import batch_files
from collections import Counter
import hashlib,json
from reset_fragments import ROOT

def load(path):
    return json.loads(path.read_text(encoding='utf8'))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inside(subject,other,w,h):
    x,y,r,b=subject
    l,t,u,v=other
    radius=max((r-x)*w,(b-y)*h)
    return abs((l+u-x-r)*w/2)<=radius and abs((t+v-y-b)*h/2)<=radius

def audit(uid):
    import cv2
    base=ROOT/'annotation'
    water=load(base/'reset_water'/uid)
    tracks=load(base/'reset_tracks'/uid)
    people=load(base/'reset_people'/uid)
    if not (water['track_sha256']==digest(base/'reset_tracks'/uid) and tracks['review_sha256']==digest(base/'reset_people'/uid)
            and water['source']==tracks['source']==people['stats']['source_sha256']):raise ValueError(uid)
    p,=batch_files((ROOT/'acquisition'),''+uid.replace('.json','.mp4'))
    cap=cv2.VideoCapture(str(p))
    w,h=cap.get(3),cap.get(4)
    cap.release()
    if min(w,h)<=0:raise ValueError('geometry')
    results=[]
    for win in water['windows']:
        if win['context']!='consistent_water':continue
        seg={x[0]:x[1:] for x in tracks['segments'][win['segment']]}
        conflicts=[]
        for f in win['frames']:
            a,b=seg[f]
            t,d=people['teacher'][str(f)],people['detector'][str(f)]
            ids=[(i,j) for i,j in people['pairs'][str(f)] if t[i]==a and d[j]==b]
            if len(ids)!=1:raise ValueError('ambiguous provenance')
            i,j=ids[0]
            others=t[:i]+t[i+1:]+d[:j]+d[j+1:]
            if any(inside(box,other,w,h) for other in others for box in (a,b)):conflicts.append(f)
        results.append(dict(**win,competing_frames=conflicts,action='multi_target_review' if conflicts else 'role_unverified',approved=False))
    return results

if __name__=='__main__':
    dest=ROOT/'annotation/reset_competition'
    dest.mkdir(exist_ok=True)
    summary={}
    for file in (ROOT/'annotation/reset_water').glob('[0-9]*.json'):
        rows=audit(file.name)
        (dest/file.name).write_text(json.dumps(rows))
        summary[file.stem]=dict(counts=Counter(r['action'] for r in rows),isolated_frames=len({f for r in rows if not r['competing_frames'] for f in r['frames']}),approved=0)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)
