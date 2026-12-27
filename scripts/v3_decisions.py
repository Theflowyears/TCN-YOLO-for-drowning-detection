"""Causal notification merging, independent branch controls and historical diagnostics."""
from collections import Counter
import json
from pathlib import Path
from v3_infer import CFG,O,V,read,write,contract,verify,digest
from run_dual import KEYS,metrics,score,labelled,DualPolicy,associate,decide
from scripts.assess_graded import event_diagnostics
from drone_rescue.evaluation.video_alerts import interpolate_box
from drone_rescue.tracking.geometry import iou

def handovers(trace,fps):
    """Link a live B yellow to its first stable A notification, using past samples only."""
    previous={}
    pending={}
    result={}
    for o in trace['observations']:
        uid=o['semantic_id']
        if uid is None:continue
        f=o['frame']
        old=previous.get(uid)
        previous[uid]=o
        if (not old or not o['valid_semantic'] or not old['valid_semantic']
            or not 0<(f-old['frame'])/fps<=.400001 or o['match']!='stable'):
            pending.pop(uid,None)
            continue
        if old['motion_id'] is None and old['level']=='yellow' and old['event']:
            if iou(old['box'],o['box'])>=.3:
                pending[uid]=(old['event'],o['track'],f)
        elif old['track']!=o['track']:
            pending.pop(uid,None)
        if uid not in pending:continue
        event,key,start=pending[uid]
        if key!=o['track'] or (f-start)/fps>.400001 or o['level']!='tracking':
            pending.pop(uid)
            if key==o['track'] and o['level']=='yellow' and (f-start)/fps<=.400001:
                result[f,key]=event
    return result


def notify(trace,fps,*,continuous=False):
    # Keep original event IDs for scoring. Only coalesce a second yellow delivery.
    obs={(o['frame'],o['track']):o for o in trace['observations']}
    active={}
    owners={}
    delivered=[]
    links=[]
    transfers=handovers(trace,fps) if continuous else {}
    for event in trace['events']:
        key=event['track']
        f=event['frame']
        if event['level'] in ('lost','cleared'):
            active.pop(key,None)
            continue
        if event['level']=='yellow':
            o=obs[f,key]
            active[key]=event
            if continuous:
                source=transfers.get((f,key))
                if source and source not in owners:
                    owners[source]=key
                    links.append(dict(frame=f,kept=source,merged=event['event']))
                    continue
                delivered.append(event)
                continue
            if o['match']=='stable' and o['motion_id'] is not None and o['semantic_id'] is not None:
                b='B:'+str(o['semantic_id'])
                prev=active.get(b)
                if prev and 0<=(f-prev['frame'])/fps<=.4 and prev['event'] not in owners:
                    old=obs[prev['frame'],b]
                    if iou(old['box'],o['box'])>=.3:
                        owners[prev['event']]=key
                        links.append(dict(frame=f,kept=prev['event'],merged=event['event']))
                        continue
        delivered.append(event)
    trace.update(deliveries=delivered,coalesced=links)

def video_masks(rows):
    result={}
    for r in rows:
        if 'video_mask' not in r:continue  # Historical V2/V3 caches only have counts.
        mask=r['video_mask']
        if (len(mask)!=16 or not all(type(x) is bool for x in mask) or not mask[-1]
                or sum(mask)!=r['valid_steps']):
            raise ValueError('invalid semantic observation mask')
        result[r['frame'],r['track']]=mask
    return result


def combine(a,b,policy,*,strict_identity=True):
    if a and b and any(a[k]!=b[k] for k in KEYS):raise ValueError('unaligned video')
    r={k:(a or b)[k] for k in KEYS}
    x,y=[branch['evidence'] if branch else [] for branch in (a,b)]
    def run(left,right,internal=False):
        masks=video_masks(right)
        trace=decide(associate(left,right,strict_identity=strict_identity),r['fps'],r['frame_count'],policy,
                     semantic_internal=internal,explain=True,strict_identity=strict_identity)
        for obs in trace['observations']:
            mask=masks.get((obs['frame'],obs['semantic_id']))
            if mask is not None:
                obs.update(video_mask=mask,video_steps=sum(mask))
        notify(trace,r['fps'],continuous=strict_identity)
        return trace
    if a:r['motion_result']=run(x,[])
    if b:r['semantic_result']=run([],y,True)
    r['graded']=run(x,y)
    return r

def replay(cfg,streams,check=True,*,strict_identity=True):
    legacy=contract(cfg)
    for k,d in streams.items():
        if check:verify(legacy,k)
        if d['weights']!=digest(cfg[k]) or d['checksum']!=digest(d['rows']):
            raise ValueError('invalid evidence')
        if check:
            from dual_infer import inputs
            features='motion32_mask_v3' if k=='semantic' else cfg['features']
            key=digest([cfg[k],cfg['tracking'],features,inputs(d['rows']),d['device'],d['code']])
            if key!=d['key']:raise ValueError('cache provenance mismatch')
    p=DualPolicy(**cfg['policy'])
    n=len(next(iter(streams.values()))['rows'])
    a,b=[streams.get(k,{}).get('rows',[None]*n) for k in ('motion','semantic')]
    return dict(schema_version=3,architecture=cfg['architecture'],diagnostic_only=True,
                config_sha256=digest(cfg),policy=cfg['policy'],tracking=cfg['tracking'],
                mode='joint' if len(streams)==2 else next(iter(streams)),
                association='mutual_margin_v3' if strict_identity else 'legacy_v2',
                rows=[combine(l,r,p,strict_identity=strict_identity) for l,r in zip(a,b,strict=True)])

def mistakes(r,level='yellow'):
    obs=r['graded']['observations']
    index={(o['frame'],o['track']):o for o in obs}
    wrong=[]
    for e in r['graded']['events']:
        if e['level']!=level:continue
        f=e['frame']
        targets=[interpolate_box(b,f) for (start,stop),b in zip(r['events'],r['event_targets'],strict=True)
                 if start<=f<stop]
        if not targets:continue
        o=index[f,e['track']]
        overlap=lambda q:max(iou(q['box'],t) for t in targets)
        best=overlap(o)
        if best>=.30: continue
        other=[q for q in obs if q['frame']==f and overlap(q)>=.30]
        reason=('ambiguous_assignment' if o['match']=='ambiguous' else
                'concurrent_target_scored' if other else
                'partial_overlap' if best>0 else 'no_target_scored_at_alert')
        wrong.append(dict(frame=f,source_frame=r['start_frame']+f,track=e['track'],group=r['group'],
                          video_sha256=r['video_sha256'],target_iou=best,match=o['match'],reason=reason,
                          other_tracks=[q['track'] for q in other],box=o['box'],targets=targets))
    return wrong

def historical(report):
    labels=read('outputs/joint/maritime-waterborne-rescue-diagnostic.json')
    reference=read(O/'baseline/E14.json')
    for d,base,r in zip(labels,reference['rows'],report['rows'],strict=True):
        if any(base[k]!=r[k] for k in KEYS):raise ValueError('different intervals')
        d['video_sha256']=base['video_sha256']
    wrong=[]
    for r in labelled(reference,labels):wrong.extend(mistakes(r))
    if len(wrong)!=30:raise ValueError('V2 error count changed')
    out=O/'reports/wrong_targets_v2.json'
    if not out.exists():
        write(out,dict(counts=Counter(r['reason'] for r in wrong),rows=wrong))
    result=score(report,labels)
    for raw,full,old in zip(report['rows'],labelled(report,labels),reference['rows'],strict=True):
        raw['wrong_targets']=mistakes(full)
        raw['diagnostics']=list(event_diagnostics(full,dict(confirm=report['policy']['solo'])))
        raw['reference']=old['graded']
    return result

def controls(cfg,streams,*,strict_identity=True):
    variant={}
    for k in streams:
        r=replay(cfg,{k:streams[k]},False,strict_identity=strict_identity)
        label=k+'_result'
        for row in r['rows']:row['graded']=row[label]
        variant[label]=historical(r)['graded']
    a=streams['motion']
    rows=[dict(r,evidence=[dict(x,risk=0.,action=0.) for x in r['evidence']]) for r in a['rows']]
    zero=dict(streams,motion=dict(a,rows=rows,checksum=digest(rows)))
    variant['motion_zero']=historical(replay(cfg,zero,False,strict_identity=strict_identity))['graded']
    return variant

if __name__=='__main__':
    cfg=read(CFG)
    historical(read(O/'baseline/E14.json'))
    print(read(O/'reports/wrong_targets_v2.json')['counts'])
