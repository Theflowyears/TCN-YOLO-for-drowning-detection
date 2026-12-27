"""Screen anchored candidates for water context using only existing frozen weights."""
import json
from collections import defaultdict,Counter
from reset_tracks import ROOT
from reset_people import save,sha
from v3_concurrent_water import scores,water

def main():
    encode=water.encoder()
    import sys
    for batch in sys.argv[1:] or ['track6','role7']:
        if batch not in ('track6','role7','role8','role9'):raise ValueError(batch)
        folder=ROOT/'registry'/('anchored_'+batch)
        rows=list(map(json.loads,(folder/'windows.jsonl').read_text().splitlines()))
        summary=[]
        for m in json.loads((ROOT/'acquisition'/batch/'manifest.json').read_text()):
            if m.get('status')=='blocked':continue
            p=ROOT.parents[2]/m['path']
            if m['blind'] or sha(p)!=m['sha256']:raise ValueError(p)
            req=defaultdict(dict)
            for k,r in enumerate(rows):
                if r['source']!=m['sha256']:continue
                if r['evidence']!=sha(ROOT/'annotation'/batch/(p.stem+'.json')):raise ValueError(p)
                for i in (0,7,15):
                    x=r['observations'][i]
                    req[x['frame']][k]=x['box']
            if not req:continue
            data=scores(p,req,encode)
            for k,r in enumerate(rows):
                if r['source']!=m['sha256']:continue
                ev=[a for a in data if a['track']==k]
                if len(ev)!=3:raise ValueError('incomplete review')
                summary.append(dict(window=k,uid=p.stem,evidence=ev,context=water.screen([a['scores'] for a in ev]),approved=False))
        if len(summary)!=len(rows):raise ValueError('coverage')
        save(folder/'water.json',dict(rev=water.REV,prompts=water.PROMPTS,windows=summary))
        print(batch,Counter(r['context'] for r in summary),flush=True)
if __name__=='__main__':main()
