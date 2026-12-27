"""Screen non-overlapping unlabelled track runs for SSL review only."""
from collections import Counter
from datetime import datetime
import json
from reset_semantic_candidates import decode, ROOT, read, sha, batch_files
from reset_ssl_balance import folds

def lines(p):
    return map(json.loads,p.read_text(encoding='utf8').splitlines())

def main():
    reg=ROOT/'registry'
    ann=ROOT/'annotation'
    cross=read(reg/'reset_crossbatch/report.json')
    blocked={x[k] for x in cross['matches'] for k in ('uid','other')}
    assets={a['path']:a for a in lines(reg/'reset_overlap/assets.jsonl')}
    blocked.update(assets[x[k]]['sha256'] for x in lines(reg/'reset_overlap/pairs.jsonl') for k in ('a','b'))
    blocked.update(r['sha'] for r in lines(reg/'sources.jsonl'))
    blocked.update(r['sha256'] for r in lines(reg/'reset_inventory/ssl_sources.jsonl'))
    reserved={(r['source'],f) for r in lines(reg/'reset_semantic_candidates/windows.jsonl') for f in r['frames']}
    out=reg/'reset_track_ssl'
    out.mkdir(exist_ok=True)
    for file in (ann/'reset_water').glob('[0-9]*.json'):
        obj=read(file)
        reserved.update((obj['source'],f) for w in obj['windows'] if w['context']=='consistent_water' for f in w['frames'])
    rows=[]
    counts=Counter()
    used=set()
    checked=set()
    for p in sorted((ann/'reset_tracks').glob('[0-9]*.json')):
        t=read(p)
        h=t['source']
        if h not in cross['checked']:
            continue
        if h in checked:raise ValueError('duplicate')
        checked.add(h)
        if h in blocked:
            counts['held_sources']+=1
            continue
        video,=batch_files(ROOT/'acquisition',p.stem+'.mp4')
        m=read(video.with_suffix('.json'))
        if (not m['rights'] or m['status']!='pending_review' or m['blind']!=0 or
            m['sha256']!=h or sha(video)!=h or t['review_sha256']!=sha(ann/'reset_people'/p.name)):
            raise ValueError(p)
        day=datetime.strptime(m['taken'],'%m.%d.%Y').date().isoformat()
        for idx,seg in enumerate(t['segments']):
            seq=[]
            for f,a,b in seg:
                if not 0<=f<m['frames']:raise ValueError('invalid index')
                if (h,f) in reserved or (h,f) in used:
                    seq=[]
                    continue
                if seq and not 0<(f-seq[-1])/m['fps']<=.2:seq=[]
                seq.append(f)
                if len(seq)==16:
                    used.update((h,n) for n in seq)
                    rows.append(dict(source=h,day=day,video=p.stem,segment=idx,frames=seq,
                                     evidence=t['review_sha256'],approved=False,training=False))
                    seq=[]
    if len(used)!=16*len(rows) or used & reserved:raise ValueError('overlap')
    pixels=Counter(px for r in lines(reg/'reset_semantic_candidates/windows.jsonl') for px in r['pixels'])
    for h in sorted({r['source'] for r in rows}):
        subset=[r for r in rows if r['source']==h]
        video,=batch_files(ROOT/'acquisition',subset[0]['video']+'.mp4')
        frames={f for r in subset for f in r['frames']}
        cache=out/(h+'.json')
        if not cache.exists() or set(read(cache))!=set(map(str,frames)):
            cache.write_text(json.dumps(decode(video,frames)))
        data=read(cache)
        for r in subset:
            ts,hashes=zip(*(data[str(f)] for f in r['frames']))
            r.update(pts=ts,pixels=hashes)
            pixels.update(hashes)
    before=len(rows)
    rows=[r for r in rows if all(pixels[k]==1 for k in r['pixels']) and
          all(.05<=t-s<=.15 for s,t in zip(r['pts'],r['pts'][1:]))]
    days=Counter(r['day'] for r in rows)
    split=folds({d:n*16 for d,n in days.items()}) if days else []
    report=dict(checked=len(checked),held=counts['held_sources'],sources=len({x['source'] for x in rows}),
                days=len(days),windows=len(rows),rejected_windows=before-len(rows),candidate_frames=len(rows)*16,approved=0,
                proxy_only=True,folds=split,missing='verified session, domain and scene checks')
    out=reg/'reset_track_ssl'
    out.mkdir(exist_ok=True)
    (out/'windows.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k!='folds'},[round(x['max_fraction'],3) for x in split])

if __name__=='__main__':main()
