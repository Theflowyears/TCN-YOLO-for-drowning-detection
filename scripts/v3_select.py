"""Development-only policy selection. No model updates or blind labels."""
from collections import defaultdict
from dataclasses import asdict
import math
from statistics import median
from v3_decisions import KEYS,associate,decide,metrics,labelled,read,replay
from v3_infer import sha
from v3_split import load_approved
from prepare_dual import canonical
from drone_rescue.inference.dual import grid


def verify_cards(cfg,partition):
    cards=cfg.get('training_cards',{})
    for branch,keys in [('motion',('detector','temporal','aerial')),('semantic',('detector','temporal'))]:
        for name in keys:
            h=cfg[branch][name]['sha256']
            card=cards.get(h,{})
            if (card.get('partition_sha256')!=partition or card.get('diagnostic_only') is not False
                    or card.get('weights_sha256')!=h or card.get('reviewed') is not True):
                raise ValueError('missing clean model provenance '+branch+'/'+name)


def coverage(refs):
    intervals=defaultdict(list)
    seen=set()
    positive=set()
    for r in refs:
        h=r['video_sha256']
        start,stop=r['start_frame'],r['end_frame']
        if (not math.isfinite(r['fps']) or r['fps']<=0 or not 0<=start<stop
                or stop-start!=r['frame_count'] or any(l<stop and start<u for l,u in intervals[h])):
            raise ValueError('invalid or overlapping development intervals')
        intervals[h].append((start,stop))
        if r['events']:positive.add(r['group'])
        if not isinstance(r['event_ids'],list) or len(r['event_ids'])!=len(r['events']):raise ValueError('event identity required')
        for uid in r['event_ids']:
            if not isinstance(uid,str) or not uid.strip():raise ValueError('missing event')
            uid=uid.strip().casefold()
            if (r['group'],uid) in seen:
                raise ValueError('missing or repeated event')
            seen.add((r['group'],uid))
    background=metrics(refs)['red']['background_seconds']
    if len(positive)<10 or len(seen)<30 or background<7200:
        raise ValueError(f'development insufficient: {len(positive)}/10 groups, {len(seen)}/30 events, {background}/7200 s')
    return dict(positive_groups=len(positive),events=len(seen),background_seconds=background)


def rank(m,baseline):
    y,r=m['yellow'],m['red']
    b=baseline['red']
    if not b['background_seconds'] or not r['background_seconds']:raise ValueError('missing background')
    if r['false_per_minute']>min(1,b['false_per_minute']):return None
    if any(r.get(k,0)>b.get(k,0) for k in ('wrong_target','duplicate')):return None
    if y.get('wrong_target',0)>baseline['yellow'].get('wrong_target',0):return None
    pairs=[v-b['matched_indices'][k] for k,v in r['matched_indices'].items() if k in b['matched_indices']]
    # Fixed predictions and decision loop have identical inference cost. Prefer paired evidence on a tie.
    return (r['hits'],y['hits'],-y['false_alerts'],bool(pairs),-median(pairs) if pairs else 0.)


def select(cases):
    refs=[r for r,_ in cases]
    stats=coverage(refs)
    groups=sorted({r['group'] for r in refs})
    folds=[None,*groups]
    baselines={g:metrics([r for r in refs if r['group']!=g]) for g in folds}
    winners={g:None for g in folds}
    trials=[]
    for policy in grid():
        rows=[dict(ref,graded=decide(pairs,ref['fps'],ref['frame_count'],policy,strict_identity=True))
              for ref,pairs in cases]
        for g in folds:
            m=metrics([r for r in rows if r['group']!=g])
            key=rank(m,baselines[g])
            if g is None:trials.append(dict(policy=asdict(policy),metrics=m,rank=key))
            if key is None or (winners[g] and key<=winners[g]['rank']):continue
            test=metrics([r for r in rows if r['group']==g]) if g is not None else None
            winners[g]=dict(group=g,policy=asdict(policy),rank=key,heldout=test)
    if len(trials)!=162:raise ValueError('changed policy budget')
    return dict(coverage=stats,trials=trials,baseline=baselines[None],heldout=[winners[g] for g in groups],
                selected=winners[None] if all(winners.values()) else None)


def run(manifest,split):
    spec=read(manifest)
    def checked(key):
        p=manifest.parent/spec[key]['file']
        if sha(p)!=spec[key]['sha256']:raise ValueError('changed '+key)
        return read(p)
    if not any(not f['masked'] for f in load_approved(split).values()):raise ValueError('missing reviewed training data')
    frozen=read(split)
    baseline=checked('baseline')
    if (baseline.get('frozen') is not True or baseline.get('lineage_verified') is not True
        or baseline.get('diagnostic_only') is not False or baseline.get('partition_sha256')!=frozen['partition_sha256']):
        raise ValueError('clean frozen B0 required')
    dev={s['source_sha256']:s for s in frozen['sources'] if s['split']=='development'}
    labels=checked('development')
    for label in labels:
        src=dev.get(label['video_sha256'])
        if (not src or label.get('split')!='development' or label.get('background_verified') is not True
            or label.get('annotation_source') not in ('publisher_verified','human_verified')
            or label.get('auto_proposal') or canonical(src['group'])!=canonical(label['group'])):
            raise ValueError('unverified or reserved development data')
        label['group']=src['canonical_group']
    if not labels:raise ValueError('missing development labels')
    refs=labelled(baseline,labels)
    ids={tuple(l[k] for k in KEYS[:3]):l['event_ids'] for l in labels}
    for ref in refs:ref['event_ids']=ids[tuple(ref[k] for k in KEYS[:3])]
    coverage(refs)
    cfg=checked('config')
    streams={k:checked(k) for k in ('motion','semantic')}
    verify_cards(cfg,frozen['partition_sha256'])
    videos=set()
    for stream in streams.values():
        for row in stream['rows']:
            key=(row['video'],row['video_sha256'])
            if key not in videos and sha(key[0])!=key[1]:raise ValueError('changed development video')
            videos.add(key)
    replay(cfg,streams)
    cases=[]
    for a,b,ref in zip(streams['motion']['rows'],streams['semantic']['rows'],refs,strict=True):
        if any(a[k]!=b[k] or a[k]!=ref[k] for k in KEYS):raise ValueError('different intervals')
        cases.append((ref,list(associate(a['evidence'],b['evidence'],strict_identity=True))))
    return dict(select(cases),diagnostic_only=True,inputs=spec,partition_sha256=frozen['partition_sha256'],code=sha(__file__))
