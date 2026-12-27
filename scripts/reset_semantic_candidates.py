"""Recover exact frame, presentation time and two localization records for semantic candidates."""
import json,hashlib,math
from collections import Counter
import cv2
from reset_fragments import ROOT
from reset_batches import batch_files

def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def decode(video,frames):
    cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    data={}
    try:
        for f in range(max(frames)+1):
            if not cap.grab():raise ValueError('truncated video')
            if f in frames:
                ok,img=cap.retrieve()
                if not ok:raise ValueError(f)
                t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                if not math.isfinite(t) or t<0:raise ValueError('invalid clock')
                data[f]=(t,hashlib.sha256(img.tobytes()).hexdigest())
    finally:cap.release()
    return data

def main():
    dest=ROOT/'registry/reset_semantic_candidates'
    dest.mkdir(exist_ok=True)
    ann=ROOT/'annotation'
    cross=read(ROOT/'registry/reset_crossbatch/report.json')
    hold={r[k] for r in cross['matches'] for k in ('uid','other')}
    rows=[]
    for p in sorted((ann/'reset_competition').glob('[0-9]*.json')):
        windows=[w for w in read(p) if w['action']=='role_unverified' and not w['competing_frames']]
        if not windows:continue
        trackfile=ann/'reset_tracks'/p.name
        tracks=read(trackfile)
        water=read(ann/'reset_water'/p.name)
        video,=batch_files(ROOT/'acquisition',p.stem+'.mp4')
        meta=read(video.with_suffix('.json'))
        h=tracks['source']
        if (not meta['rights'] or meta['blind']!=0 or meta['status']!='pending_review' or sha(video)!=h or
            meta['sha256']!=h or water['track_sha256']!=sha(trackfile) or tracks['review_sha256']!=sha(ann/'reset_people'/p.name)):
            raise ValueError(p)
        frames={f for w in windows for f in w['frames']}
        cache=dest/(h+'.json')
        data=read(cache) if cache.exists() else {}
        if set(data)!=set(map(str,frames)):
            data={str(k):v for k,v in decode(video,frames).items()}
            cache.write_text(json.dumps(data))
        for w in windows:
            ids=w['frames']
            if len(ids)!=16 or w not in [dict(x,action='role_unverified',approved=False,competing_frames=[]) for x in water['windows'] if x['context']=='consistent_water']:raise ValueError(w)
            coords={f:(a,b) for f,a,b in tracks['segments'][w['segment']]}
            ts,hashes=zip(*(data[str(f)] for f in ids))
            issues=[]
            if h in hold:issues.append('source_overlap')
            if h not in cross['checked']:issues.append('crosscheck_pending')
            if any(not .05<=t-s<=.15 for s,t in zip(ts,ts[1:])):issues.append('clock')
            if len(set(hashes))<16:issues.append('duplicate_pixels')
            rows.append(dict(source=h,video=p.stem,group=meta['taken'],segment=w['segment'],frames=ids,pts=ts,
                         boxes=[coords[f] for f in ids],pixels=hashes,issues=issues,role=None,approved=False))
        print(p.name,len(windows),flush=True)
    counts=Counter((r['source'],f) for r in rows for f in r['frames'])
    for r in rows:
        if any(counts[r['source'],f]>1 for f in r['frames']):r['issues'].append('shared_frames')
    (dest/'windows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    summary=dict(windows=len(rows),unique_frames=len(counts),issues=Counter(k for r in rows for k in r['issues']),awaiting_role_only_after_initial_checks=sum(not r['issues'] for r in rows),approved=0)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':main()
