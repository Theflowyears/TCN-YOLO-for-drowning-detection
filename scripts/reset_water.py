"""Screen paired crops for water context. No inferred behavior or role."""
from reset_batches import batch_files
from collections import Counter,defaultdict
from pathlib import Path
import json
from reset_fragments import ROOT
from v3_concurrent_water import scores,water,sha

def main():
    out=ROOT/'annotation/reset_water'
    out.mkdir(exist_ok=True)
    encode=None
    totals=[]
    for path in sorted((ROOT/'annotation/reset_tracks').glob('[0-9]*.json')):
        data=json.loads(path.read_text())
        if not data['segments']:continue
        video,=batch_files((ROOT/'acquisition'),''+path.stem+'.mp4')
        if sha(video)!=data['source'] or sha(ROOT/'annotation/reset_people'/path.name)!=data['review_sha256']:
            raise ValueError('changed input')
        windows=[]
        req=defaultdict(dict)
        for k,seq in enumerate(data['segments']):
            for j in range(0,len(seq)-15,16):
                chunk=seq[j:j+16]
                for i in (0,7,15):
                    f,a,b=chunk[i]
                    req[f][2*k]=a
                    req[f][2*k+1]=b
                windows.append((k,[p[0] for p in chunk]))
        cache=out/path.name
        old=json.loads(cache.read_text()) if cache.exists() else {}
        reuse=(old.get('track_sha256')==sha(path) and old.get('source')==data['source']
               and old.get('rev')==water.REV and old.get('prompts')==water.PROMPTS
               and len(old.get('evidence',[]))==6*len(windows))
        if not reuse and encode is None:encode=water.encoder()
        evidence=old['evidence'] if reuse else scores(video,req,encode)
        lookup={(r['frame'],r['track']):r['scores'] for r in evidence}
        rows=[]
        for k,frames in windows:
            labels=[water.screen([lookup[frames[i],2*k+b] for i in (0,7,15)]) for b in (0,1)]
            state=labels[0] if labels[0]==labels[1] else 'disagreement'
            rows.append(dict(segment=k,frames=frames,context=state,both=labels))
        summary=dict(uid=path.stem,counts=Counter(x['context'] for x in rows),unique_water_frames=len({f for r in rows if r['context']=='consistent_water' for f in r['frames']}),approved=0)
        (out/path.name).write_text(json.dumps(dict(summary=summary,windows=rows,evidence=evidence,track_sha256=sha(path),source=data['source'],rev=water.REV,prompts=water.PROMPTS,role=None)))
        print(summary,flush=True)
        totals.append(summary)
    (out/'summary.json').write_text(json.dumps(totals,indent=2))
if __name__=='__main__':main()
