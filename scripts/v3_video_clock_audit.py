"""Paired E19 vs clocked B replay. Use identical A evidence for both decisions."""
from collections import Counter,defaultdict
import json
from v3_decisions import CFG,O,read,replay,historical,controls,write,video_masks
from run_v3 import sha


def audit(before,after):
    stats=Counter()
    deltas=[]
    for a,b in zip(before,after,strict=True):
        if a['video_sha256']!=b['video_sha256']:raise ValueError('different recording')
        slots={r['frame']:i for i,r in enumerate(b['tracking'])}
        hits=defaultdict(set)
        for row in b['tracking']:
            for t in row['tracks']:hits[t['track']].add(slots[row['frame']])
        if a['tracking']!=b['tracking']:stats['changed_tracker_clips']+=1
        old={(r['frame'],r['track']):r for r in a['evidence']}
        stats['before']+=len(old)
        masks=video_masks(b['evidence'])
        for r in b['evidence']:
            stats['after']+=1
            k=r['frame'],r['track']
            i=slots[k[0]]
            if any(v and i-15+j not in hits[k[1]] for j,v in enumerate(masks[k])):
                raise ValueError('unsupported semantic evidence')
            if k in old:
                prev=old.pop(k)
                stats['paired']+=1
                stats['lower_count']+=prev['valid_steps']>r['valid_steps']
                stats['now_weak']+=prev['valid_steps']>=8>r['valid_steps']
                delta=abs(r['action']-prev['action'])
                deltas.append(delta)
                stats['changed_scores']+=delta>1e-4
            else:stats['new']+=1
        stats['removed']+=len(old)
    return dict(stats,mean_abs_change=sum(deltas)/len(deltas) if deltas else None,
                max_abs_change=max(deltas,default=None))


def main():
    cfg=read(CFG)
    paths={k:O/'tracking/E19'/(k+'.json') for k in ('motion','semantic')}
    paths['clocked']=O/'tracking/E25_clock/semantic.json'
    source={k:read(v) for k,v in paths.items()}
    baseline={k:source[k] for k in ('motion','semantic')}
    current=dict(baseline,semantic=source['clocked'])
    old=historical(replay(cfg,baseline,strict_identity=False))
    if json.loads(json.dumps(old))!=read(O/'evaluation/E19.json'):raise ValueError('baseline changed')
    report=replay(cfg,current,strict_identity=False)
    new=historical(report)
    if old['motion_result']!=new['motion_result']:raise ValueError('motion evidence changed')
    changes=audit(source['semantic']['rows'],source['clocked']['rows'])
    summary=dict(diagnostic_only=True,parent='E19',variable='B fixed 16 clock slots',
                 checksum={k:sha(v) for k,v in paths.items()},changes=changes,
                 before=old,after=new,controls=controls(cfg,current,strict_identity=False),
                 seconds=source['clocked']['seconds'],peak_bytes=source['clocked']['peak_bytes'])
    dest=O/'evaluation/E25_clock'
    write(dest/'replay.json',report)
    write(dest/'report.json',summary)
    print(json.dumps(changes))
    print(json.dumps(new['graded']))


if __name__=='__main__':main()
