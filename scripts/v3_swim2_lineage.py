"""Trace historical motion supervision to original identity, frame and view flags."""
from collections import Counter,defaultdict
from pathlib import Path
import statistics
import torch
from v3_swim2_domain import DEST,read,sha,dump,O,domain,inventory


def audit(pack,index,fixtures):
    groups=Counter()
    unique=defaultdict(set)
    location=defaultdict(dict)
    rows=[]
    offset=0
    for i,(h,t,f,y,n) in enumerate(zip(*(pack[k] for k in ('source_sha256','track_ids','frame_ids','labels','lengths')),strict=True)):
        n=int(n)
        label=int(y)
        track=str(t)
        if len(f)!=n or n!=int(pack['mask'][i].sum()):raise ValueError('broken temporal allocation')
        x=pack['features'][offset:offset+n]
        offset+=n
        state='other_sources'
        if h in index:
            state=fixtures.get((h,track),'other_swim2')
            rows.append(dict(window=i,track=track,source=h,frames=f,label=label,review=state,
                             view=index[h]['estimate'],action='quarantine'))
        key=f'{state}/{label}'
        groups[key]+=1
        for frame,v in zip(f,x[:,30],strict=True):
            unique[key].add((h,frame))
            pos=location[key].setdefault((h,track,frame),float(v))
            if not 0<=pos<=1 or abs(pos-float(v))>1e-6:raise ValueError('contradictory position')
    if offset!=len(pack['features']):raise ValueError('unallocated motion data')
    return dict(windows=sum(groups.values()),negative=sum(v for k,v in groups.items() if k.endswith('/0')),
                groups={k:dict(windows=v,original_frames=len(unique[k]),person_frames=len(location[k]),
                    median_y=statistics.median(location[k].values())) for k,v in groups.items()},swim2=rows)


def run():
    report=DEST/'report.json'
    r=read(report)
    idx=inventory()
    if (r['code']!=sha(Path(__file__).with_name('v3_swim2_domain.py')) or
        len(idx)!=len(r['rows']) or set(idx)!={s['source'] for s in r['rows']}):
        raise ValueError('incomplete view review')
    for s in r['rows']:
        path=DEST/(s['source']+'.json')
        if (sha(path)!=s['evidence'] or domain(read(path)['scores'])!=s['estimate']
                or any(s[k]!=v for k,v in idx[s['source']].items())):
            raise ValueError('source mismatch')
        idx[s['source']]=s
    fixture=O/'annotation/teacher/fixtures.json'
    data=read(fixture)
    if data['code']!=sha(Path(__file__).with_name('v3_fixture_review.py')):raise ValueError('stale fixture evidence')
    flags={(r['source_sha256'],str(r['track'])):r['state'] for r in data['rows']}
    results={}
    for view in ('surface','aerial'):
        path=O.parent/'dual_v2'/(view+'.pt')
        pack=torch.load(path,weights_only=True,map_location='cpu')
        results[view]=dict(input_sha256=sha(path),**audit(pack,idx,flags))
        print(view,results[view]['groups'])
    dump(DEST/'lineage.json',dict(code=sha(__file__),domain=sha(report),fixtures=sha(fixture),results=results,
        diagnostic_only=True,approved_frames=0,blind=0))


if __name__=='__main__':run()
