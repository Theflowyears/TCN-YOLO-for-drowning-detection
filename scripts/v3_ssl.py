"""New unlabeled temporal diagnostic, never draw from old annotation intervals or held-out videos."""
import json,sys,random,subprocess,math
from collections import defaultdict,Counter
from pathlib import Path
import cv2,torch,numpy as np
from prepare_dual import canonical,sha,read
from scripts.historical_holdouts import protection
from drone_rescue.temporal.motion import MOTION_PROFILE,motion_patch
from drone_rescue.tracking.tracker import TrackManager
from drone_rescue.tracking.geometry import Detection
from v3_pair import features

O=Path('outputs/experiments/dual_v3')
P=O/'pretraining'
def corpus():
    reg=O/'registry'
    inv=read(O.parent/'joint_1215/dvids_triage/inventory.json')['rows']
    banned=protection(Path('outputs/joint'))['blocked']
    blocked={canonical(g) for g in banned['group']}|{'dvids:743305'}
    used=defaultdict(list)
    for r in map(json.loads,(reg/'tracks.jsonl').read_text().splitlines()):
        used[r['source_sha256']].append((r['first'],r['stop']))
    for r in inv:
        group=canonical(r['group'])
        h=r['sha256']
        if (r['bucket']!='train_candidate' or r['rights']!='public domain' or group in blocked
            or h in banned['hash'] or r['video_id'] in banned['video']):continue
        p=Path(r['path'])
        meta=read(p.with_suffix('.source.json'))
        if h!=meta['sha256'] or sha(p)!=h or meta['rights']!='public domain':raise ValueError('changed source')
        yield r,used[h]

def extract():
    from ultralytics import YOLO
    weights=Path('../drone-rescue-detection/yolo26n.pt')
    model=YOLO(weights)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    for r,used in corpus():
        out=P/(r['video_id']+'.pt')
        key=(r['sha256'],sha(weights),sha(__file__),used)
        if out.is_file():
            if torch.load(out,weights_only=True)['key']!=key:raise ValueError('stale features')
            continue
        cap=cv2.VideoCapture(r['path'])
        fps=cap.get(cv2.CAP_PROP_FPS)
        manager=TrackManager(max_age=math.floor(fps*.4),min_hits=1,max_area_ratio=3.)
        records=defaultdict(list)
        buf=[]
        def flush():
            if not buf:return
            results=model.predict([im for _,im in buf],device='cpu',imgsz=384,classes=[0],conf=.25,verbose=False)
            for (f,im),pred in zip(buf,results,strict=True):
                det=[Detection(0,tuple(b),float(c)) for b,c in zip(pred.boxes.xyxyn.tolist(),pred.boxes.conf.tolist())]
                for t in manager.update(det,f):
                    if t.last_index!=f:continue
                    patch=motion_patch(im,t.bbox)
                    if patch is not None:records[t.track_id].append((f,t.bbox,patch))
                manager.clear_finished()
            buf.clear()
        try:
            j=0
            for f in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
                if not cap.grab():break
                if f!=round(j*fps/10):continue
                j+=1
                if any(a-.5*fps<=f<b+.5*fps for a,b in used):continue
                ok,im=cap.retrieve()
                if not ok:raise ValueError('frame decode failed')
                buf.append((f,im))
                if len(buf)>=8:flush()
            flush()
        finally:cap.release()
        windows=[]
        for track,seq in records.items():
            start=0
            for i in range(len(seq)):
                if i and (seq[i][0]-seq[i-1][0])/fps>.151:start=i
                if i-start+1==16:
                    chunk=seq[start:i+1]
                    x,_=features([(f/fps,b,p) for f,b,p in chunk])
                    windows.append(dict(x=x,frames=[f for f,_,_ in chunk],track=track,
                        view='aerial' if np.median([b[3]-b[1] for _,b,_ in chunk])<.05 else 'surface'))
                    start=i+1
        torch.save(dict(key=key,group=canonical(r['group']),source=r['source'],windows=windows),out)
        print(r['video_id'],len(windows),flush=True)

def build():
    groups=defaultdict(list)
    for path in P.glob('[0-9]*.pt'):
        d=torch.load(path,weights_only=True)
        for w in d['windows']:
            groups[d['group']].append(dict(w,sha256=d['key'][0],group=d['group']))
    result=dict(diagnostic_only=True,groups={g:len(v) for g,v in groups.items()},
        unique_raw_frames=len({(w['sha256'],f) for rows in groups.values() for w in rows for f in w['frames']}),
        approved_for_quota=0,reason='Unlabeled CPU detector tracks. View inferred from scale, not signed off.')
    windows=[]
    rng=random.Random(42)
    for g in sorted(groups):
        rows=list(groups[g])
        rng.shuffle(rows)
        windows.extend(rows)
    (P/'candidate_windows.jsonl').write_text(''.join(json.dumps({k:v for k,v in w.items() if k!='x'})+'\n' for w in windows))
    if len(groups)<8:
        result['blocked']='need at least 8 groups including validation'
    else:
        # Stratify with an equal cap across every contributing group. No aliases across validation.
        val=sorted(groups)[-1]
        selected=[]
        from train_dual import limit
        for view in ('surface','aerial'):
            pool=[w for w in windows if w['group']!=val and w['view']==view]
            if len({w['group'] for w in pool})<7:continue
            selected.extend(pool[i] for i in limit([w['group'] for w in pool]))
        valid=[w for w in windows if w['group']==val]
        result.update(train=len(selected),validation=len(valid),val_group=val)
        if selected and valid and len(selected)+len(valid)>=100:
            pack=selected+valid
            data=dict(features=torch.stack([w['x'] for w in pack]),feature_profile=MOTION_PROFILE,
                clips=[w['group'] for w in pack],source_groups=sorted(groups),diagnostic_only=True,
                validation_groups=[val],frames=[w['frames'] for w in pack],sources=[w['sha256'] for w in pack])
            torch.save(data,P/'diagnostic_inputs.pt')
        else:result['blocked']='insufficient source-balanced windows'
    (P/'candidate_report.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':
    extract()
    build()
