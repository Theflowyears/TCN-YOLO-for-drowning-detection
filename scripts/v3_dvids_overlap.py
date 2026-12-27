"""Flag possible reuse of footage across DVIDS exports. This cannot certify isolation."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import cv2
import numpy as np
from v3_sources import ROOT, OUT, digest, dump
from v3_sources_similarity import band_keys
from v3_split import protected, canonical

CACHE=OUT/'dvids_overlap'


def sources():
    groups,hashes,ids=protected()
    for line in (OUT.parent/'registry/sources.jsonl').read_text().splitlines():
        r=json.loads(line)
        path=Path(r['path'])
        uid=path.stem.split('.')[0]
        if (r['group_id'].startswith('dvids:') and r['sha'] not in hashes and canonical(r['group_id']) not in groups
                and uid not in ids and canonical('dvids:'+uid) not in groups):
            yield uid,path,r['sha'],'registry',canonical(r['group_id'])
    for name in ('dvids','dvids_extra','rescue_next','rescue_next/recent'):
        p=OUT/name/'manifest.json'
        if not p.exists():continue
        for row in json.loads(p.read_text()):
            if row['status']!='pending_review':continue
            uid=row['url'].split('/')[4]
            if uid in ids or canonical('dvids:'+uid) in groups or row['sha256'] in hashes:
                raise ValueError('reserved original')
            yield uid,ROOT/row['path'],row['sha256'],name,canonical('dvids:'+uid)


def sample(path):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not 1<=fps<=240 or count<1:raise ValueError('invalid clock')
        second=0
        for f in range(count):
            if not cap.grab():raise ValueError('truncated '+str(path))
            if f!=round(second*fps):continue
            second+=1
            ok,im=cap.retrieve()
            if not ok:raise ValueError('decode failed')
            gray=cv2.cvtColor(cv2.resize(im,(72,64),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
            if gray.std()<12:continue
            tiny=cv2.resize(gray,(9,8),interpolation=cv2.INTER_AREA)
            value=int.from_bytes(np.packbits(tiny[:,1:]>tiny[:,:-1]).tobytes(),'big')
            yield second-1,value
    finally:
        cap.release()


def overlaps(samples):
    index=defaultdict(set)
    for uid,frames in samples.items():
        matches=defaultdict(set)
        for sec,x in frames:
            for key in band_keys(x):
                for other,t,y in index[key]:
                    if (x^y).bit_count()<=4:
                        matches[other,t-sec].add(sec)
        for (other,offset),times in matches.items():
            starts=sorted(s for s in times if s+1 in times and s+2 in times)
            if starts:
                yield dict(uid=uid,other=other,start=starts[0],other_start=starts[0]+offset,
                           matching_seconds=len(times),runs=len(starts))
        for sec,x in frames:
            for key in band_keys(x):
                index[key].add((uid,sec,x))


def main():
    CACHE.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    samples={}
    records={}
    code=digest(Path(__file__))
    seen=set()
    for uid,path,h,name,group in sources():
        if uid in samples or h in seen or digest(path)!=h:
            raise ValueError('changed or repeated original '+uid)
        seen.add(h)
        cache=CACHE/(h+'.json')
        if not cache.exists():
            dump(cache,dict(code=code,source=h,frames=list(sample(path))))
        data=json.loads(cache.read_text())
        # Original extractor, before separating source file IDs from session IDs.
        previous='48b34bd81dbfc48d8dbab723005119274d2cfaae0b249c2187c00d0607240dda'
        if data['code'] not in (code,previous) or data['source']!=h:raise ValueError('stale fingerprint')
        samples[uid]=data['frames']
        records[uid]=dict(collection=name,group=group,sha256=h,samples=len(samples[uid]),checksum=digest(cache))
        print(uid,len(samples[uid]),flush=True)
    hits=list(overlaps(samples))
    for hit in hits:
        hit['same_group']=records[hit['uid']]['group']==records[hit['other']]['group']
    report=dict(diagnostic_only=True,code=code,clips=len(samples),samples=sum(map(len,samples.values())),
                collections=Counter(r['collection'] for r in records.values()),flags=len(hits),
                flagged_ids=sorted({r[k] for r in hits for k in ('uid','other')}),matches=hits,rows=records)
    dump(CACHE/'report.json',report)
    print(report['collections'],len(hits),flush=True)


if __name__=='__main__':main()
