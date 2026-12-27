"""E26: isolate association and identity vote changes on frozen E25 streams."""
from collections import Counter
import json
from v3_decisions import O,CFG,read,replay,historical,write,controls,notify
from run_v3 import sha


def main():
    cfg=read(CFG)
    parent=O/'evaluation/E25_clock'
    prior=read(parent/'report.json')
    paths=dict(motion=O/'tracking/E19/motion.json',semantic=O/'tracking/E25_clock/semantic.json')
    checks={k:sha(v) for k,v in paths.items()}
    if checks!=dict(motion=prior['checksum']['motion'],semantic=prior['checksum']['clocked']):
        raise ValueError('different evidence')
    streams={k:read(p) for k,p in paths.items()}
    old=replay(cfg,streams,strict_identity=False)
    before=historical(old)
    if len(old['rows'])!=23 or json.loads(json.dumps(before))!=prior['after']:
        raise ValueError('cannot reproduce parent')
    new=replay(cfg,streams)
    # Hold delivery coalescing constant. E27 is evaluated separately.
    for row in new['rows']:
        notify(row['graded'],row['fps'],continuous=False)
    after=historical(new)
    changed=[]
    counts=Counter()
    for a,b in zip(old['rows'],new['rows'],strict=True):
        def motion(r):
            return {(o['frame'],o['track']):o for o in r['graded']['observations'] if o['motion_id'] is not None}
        x,y=motion(a),motion(b)
        if x.keys()!=y.keys():raise ValueError('different motion inputs')
        for key,p in x.items():
            q=y[key]
            if p['motion']!=q['motion']:raise ValueError('motion score changed')
            counts['motion']+=1
            if (p['match'],p['semantic_id'])!=(q['match'],q['semantic_id']):
                counts['changed_links']+=1
                changed.append(dict(video=a['video_sha256'],frame=key[0],track=key[1],
                    before=p['match'],after=q['match'],old_partner=p['semantic_id'],new_partner=q['semantic_id']))
            counts['changed_votes']+=any(p[k]!=q[k] for k in ('solo_votes','fast_votes'))
        counts['changed_event_clips']+=a['graded']['events']!=b['graded']['events']
        if any(e['level']=='red' and not e['track'].startswith('A:') for e in b['graded']['events']):
            raise ValueError('video-only red')
    summary=dict(parent='E25_clock',diagnostic_only=True,checksum=checks,config=sha(CFG),
        variable='mutual identity margin and quarantine of old partner votes',counts=counts,
        code={p:sha(p) for p in ('scripts/v3_decisions.py','src/drone_rescue/inference/dual.py',__file__)},
        before=before,after=after,controls=controls(cfg,streams),changed=changed)
    dest=O/'evaluation/E26'
    write(dest/'replay.json',new)
    write(dest/'report.json',summary)
    print(counts,after['graded'])


if __name__=='__main__':main()
