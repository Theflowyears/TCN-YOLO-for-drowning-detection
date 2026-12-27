"""Screen each (recording, frame, local track) crop once across both window policies."""
from collections import Counter,defaultdict
import cv2
import torch
from v3_concurrent_extract import DEST,ROOT,read,dump,sha,source,stats
import v3_water_context as water
from v3_extra_water import cache_key

ANCHORS=(0,7,15)


def requests_for(data):
    requests=defaultdict(dict)
    for arm in ('old','new'):
        for w in data[arm]:
            for i in ANCHORS:
                f=w['frames'][i]
                k=w['track']
                b=w['boxes'][i]
                if requests[f].setdefault(k,b)!=b:
                    raise ValueError('conflicting same-track boxes')
    return requests


def crop(im,box):
    h,w=im.shape[:2]
    l,t,r,b=box
    x,y=int((l+r)*w/2),int((t+b)*h/2)
    half=max(1,int(max((r-l)*w,(b-t)*h)))
    patch=im[max(0,y-half):y+half,max(0,x-half):x+half]
    return cv2.cvtColor(cv2.resize(patch,(224,224)),cv2.COLOR_BGR2RGB)


def scores(path,requests,encode):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    batch=[]
    result=[]
    def flush():
        if not batch:return
        values=encode([im for f,k,im in batch])
        for (f,k,_),s in zip(batch,values,strict=True):
            result.append(dict(frame=f,track=k,scores=s.tolist()))
        batch.clear()
    try:
        for f in range(max(requests,default=-1)+1):
            if not cap.grab():raise ValueError('truncated')
            if f not in requests:continue
            ok,im=cap.retrieve()
            if not ok:raise ValueError('decode failed')
            for k,b in sorted(requests[f].items()):
                batch.append((f,k,crop(im,b)))
                if len(batch)==9:flush()
        flush()
    finally:cap.release()
    return result


def summarize(data,results):
    lookup={(r['frame'],r['track']):r['scores'] for r in results}
    expected={(f,k) for f,tracks in requests_for(data).items() for k in tracks}
    if len(lookup)!=len(results) or set(lookup)!=expected:raise ValueError('bad crop coverage')
    summary={}
    for arm in ('old','new'):
        frames=Counter()
        records=[]
        for w in data[arm]:
            k=w['track']
            context=water.screen([lookup[w['frames'][i],k] for i in ANCHORS])
            records.append(dict(track=k,first=w['frames'][0],context=context))
            if context=='consistent_water':frames.update(w['frames'])
        summary[arm]=dict(counts=Counter(r['context'] for r in records),unique_water_frames=len(frames),
                          concurrent_water_frames=sum(n>1 for n in frames.values()),records=records)
    return summary


def run(batch):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    folder=DEST/batch
    dest=folder/'water'
    dest.mkdir(parents=True,exist_ok=True)
    encode=None
    reports=[]
    for p in sorted(folder.glob('*.pt')):
        uid=p.stem
        row,meta,audit=source(batch,uid)
        report=read(p.with_suffix('.json'))
        if (report['digest']!=sha(p) or report['key']['source']!=row['sha256']
                or report['key']['metadata']!=meta or report['key']['audit']!=audit):
            raise ValueError('changed original')
        data=torch.load(p,weights_only=True)
        if data['key']!=report['key'] or any(stats(data,k)!=report[k] for k in ('old','new')):
            raise ValueError('changed window lineage')
        key=cache_key(dict(code=sha(__file__),input=report['digest']))
        cache=dest/(uid+'.json')
        if not cache.exists():
            req=requests_for(data)
            if req and encode is None:encode=water.encoder()
            rows=scores(ROOT/row['path'],req,encode) if req else []
            dump(cache,dict(key=key,rows=rows))
        saved=read(cache)
        if saved['key']!=key:raise ValueError('stale crop cache')
        arms=summarize(data,saved['rows'])
        reports.append(dict(uid=uid,cache=sha(cache),input=report['digest'],**arms))
        print(uid,[(a['counts'],a['unique_water_frames']) for a in arms.values()],flush=True)
        dump(dest/'report.json',dict(code=sha(__file__),diagnostic_only=True,approved_frames=0,blind=0,rows=reports))


if __name__=='__main__':
    import sys
    run('rescue_pool' if '--pool' in sys.argv else 'rescue_surf')
