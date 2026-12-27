"""E34: frozen joint inference, dark-water coarse localization and tile overlap diagnostic."""
from collections import Counter
import json
from pathlib import Path
import sys

from v3_crane_source import CLIP,END,O,OUT,REGIONS,SHA,SRC,START,region,sha
from v3_infer import CFG,read,write,digest
from v3_decisions import replay,historical,iou

TILES=[[0,0,1,1]]+[[x,y,x+.6,y+.6] for x in (0,.4) for y in (0,.4)]


def overlaps_view(box):
    return max(iou(box,t) for t in TILES)>=.8


def counterfactual(cfg,streams):
    # Only withhold evidence from alert replay. Do not change track histories or model inputs.
    filtered={}
    for name,s in streams.items():
        rows=[dict(r,evidence=[e for e in r['evidence'] if not overlaps_view(e['box'])]) for r in s['rows']]
        filtered[name]=dict(s,rows=rows,checksum=digest(rows))
    return replay(cfg,filtered,check=False)


def alerts(trace):
    index={(r['frame'],r['track']):r for r in trace['observations']}
    counts=Counter()
    events=[]
    for e in trace['events']:
        level=e['level']
        if level not in ('yellow','red'):
            continue
        o=index[e['frame'],e['track']]
        counts[level]+=1
        large=overlaps_view(o['box'])
        if large:
            counts[level+'_view_size']+=1
        events.append(dict(frame=e['frame'],track=e['track'],level=level,box=o['box'],
                           verified=o['verified'],match=o['match'],reason=e['reason'],view_size=large))
    return dict(counts=dict(counts),events=events)


def localize(row):
    tracking={x['frame']:x for x in row['tracking']}
    schedule=[round(i*(row['fps']/10)) for i in range(len(tracking))]
    if list(tracking)!=schedule or len(tracking)!=331 or len(row['tracking'])!=331:
        raise ValueError('inconsistent sampling')
    evidence=row['evidence']
    hits=Counter()
    probes=[]
    for f in REGIONS:
        frame=f-START
        expected=region(f)
        matches=[x for x in evidence if x['frame']==frame and iou(expected,x['box'])>=.30]
        detections=tracking[frame]['detections']
        best=max((iou(expected,b) for b,_,_ in detections),default=0.)
        strong=any(iou(expected,b)>=.30 and conf>=.18 for b,conf,_ in detections)
        tracked=[x['track'] for x in tracking[frame]['tracks'] if iou(expected,x['box'])>=.30]
        hits['detection']+=int(best>=.30)
        hits['strong_detection']+=int(strong)
        hits['tracking']+=int(bool(tracked))
        hits['evidence']+=int(bool(matches))
        probes.append(dict(frame=f,best_detection_iou=best,strong=strong,track_ids=tracked,
                           evidence_ids=[x['track'] for x in matches]))
    return dict(hits=dict(hits),slots=len(tracking),observations=len(evidence),probes=probes,
                view_size=sum(overlaps_view(x['box']) for x in evidence))


def trial(cfg,path,expected_hash,start):
    paths={k:path/(k+'.json') for k in ('motion','semantic')}
    streams={k:read(p) for k,p in paths.items()}
    baseline=replay(cfg,streams)
    saved=read(path/'result.json')
    if saved['rows']!=baseline['rows'] or saved['config_sha256']!=digest(cfg) or baseline['mode']!='joint':
        raise ValueError('direct vs replay mismatch')
    row,=baseline['rows']
    if (row['video_sha256']!=expected_hash or row['start_frame']!=start or
        row['end_frame']!=start+END-START or row['frame_count']!=END-START or row['fps']!=30000/1001):
        raise ValueError('wrong clip or timebase')
    variant=counterfactual(cfg,streams)['rows'][0]
    return dict(files={k:sha(p) for k,p in dict(paths,result=path/'result.json').items()},
                branch={k:dict(localize(s['rows'][0]),seconds=s['seconds'],peak_bytes=s['peak_bytes'],
                               code=digest(s['code']),device=s['device'],weights=s['weights']) for k,s in streams.items()},
                alerts=alerts(row['graded']),without_view_size=alerts(variant['graded']),
                exact_replay=True)


def regression(cfg):
    paths=dict(motion=O/'tracking/E19/motion.json',semantic=O/'tracking/E25_clock/semantic.json')
    parent=read(O/'evaluation/E26/report.json')
    if any(sha(p)!=parent['checksum'][k] for k,p in paths.items()):
        raise ValueError('changed regression cache')
    streams={k:read(p) for k,p in paths.items()}
    initial=replay(cfg,streams)
    variant=counterfactual(cfg,streams)
    before=historical(initial)['graded']
    after=historical(variant)['graded']
    return dict(inputs=parent['checksum'],before=before,after=after,
                changed_clips=[i for i,(a,b) in enumerate(zip(initial['rows'],variant['rows'],strict=True))
                               if a['graded']['events']!=b['graded']['events']])


def run(original,contrast):
    meta=read(OUT/'source.json')
    if (meta['source_sha256']!=SHA or sha(SRC)!=SHA or sha(CLIP)!=meta['contrast_sha256']
        or meta['code']!=sha(Path(__file__).with_name('v3_crane_source.py'))):
        raise ValueError('source provenance')
    cfg=read(CFG)
    raw=trial(cfg,original,SHA,START)
    changed=trial(cfg,contrast,meta['contrast_sha256'],0)
    for k in raw['branch']:
        if any(raw['branch'][k][n]!=changed['branch'][k][n] for n in ('weights','code','device')):
            raise ValueError('different inference conditions')
    legacy={r['frame']:json.loads(r['box']) for r in map(json.loads,(O/'registry/frames.jsonl').read_text().splitlines())
            if r['track']=='344'}
    scores={str(f):iou(region(f),legacy[f]) for f in REGIONS}
    report=dict(diagnostic_only=True,selected=False,approved_frames=0,blind=0,
                code=sha(Path(__file__)),config=sha(CFG),source=sha(OUT/'source.json'),
                registry=sha(O/'registry/frames.jsonl'),legacy_iou=scores,raw=raw,contrast=changed,
                regression=regression(cfg),region_count=len(REGIONS),
                limits='Coarse assistant ROIs, not person IDs, roles, event labels or performance estimates.')
    write(OUT/'report.json',report)
    for t in [raw,changed]:
        print([x['hits'] for x in t['branch'].values()],t['alerts']['counts'],t['without_view_size']['counts'])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
