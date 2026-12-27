"""Cross-check all new public batches against each other and archived 1 Hz fingerprints."""
from reset_batches import batch_files
from pathlib import Path
import hashlib,json
from v3_dvids_overlap import ROOT,OUT,CACHE,overlaps,sample,digest
import v3_dvids_overlap as mod

def main():
    dest=OUT.parent/'registry/reset_crossbatch'
    dest.mkdir(exist_ok=True)
    code=digest(Path(mod.__file__))
    old={}
    for p in CACHE.glob('*.json'):
        if len(p.stem)!=64:continue
        r=json.loads(p.read_text())
        if r['source']!=p.stem or r['code'] not in (code,'48b34bd81dbfc48d8dbab723005119274d2cfaae0b249c2187c00d0607240dda'):raise ValueError(p)
        old[p.stem]=r['frames']
    added={}
    for manifest in sorted(batch_files(OUT,'manifest.json')):
        for row in json.loads(manifest.read_text(encoding='utf-8-sig')):
            if row.get('status')!='pending_review':continue
            p=ROOT/row['path']
            h=row['sha256']
            if p.parent!=manifest.parent or not row['rights'] or row['blind']!=0 or digest(p)!=h:raise ValueError(p)
            if h in old or h in added:raise ValueError('exact overlap '+str(p))
            cache=dest/(h+'.json')
            if not cache.exists():
                tmp=cache.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(source=h,code=code,frames=list(sample(p)))))
                tmp.replace(cache)
            r=json.loads(cache.read_text())
            if r['source']!=h or r['code']!=code:raise ValueError(cache)
            added[h]=r['frames']
            print(p.stem,len(r['frames']),flush=True)
    hits=[x for x in overlaps({**old,**added}) if x['uid'] in added]
    summary=dict(previous=len(old),checked=list(added),matches=hits,approved=0)
    (dest/'report.json').write_text(json.dumps(summary,indent=2))
    print(len(added),len(hits))
if __name__=='__main__':main()
