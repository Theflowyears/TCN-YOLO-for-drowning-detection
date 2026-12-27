"""Replay the sole A motion-crop change. Independent B cache unchanged. Regression only."""
from v3_infer import CFG,O,read,inputs,infer,sha,write,digest
from v3_decisions import replay,historical


def run():
    cfg=read(CFG)
    paths=dict(motion=O/'tracking/E19/motion.json',semantic=O/'tracking/E25_clock/semantic.json')
    baseline=read(O/'evaluation/E26/report.json')
    if any(sha(p)!=baseline['checksum'][k] for k,p in paths.items()):raise ValueError('changed cache')
    streams={k:read(p) for k,p in paths.items()}
    before=historical(replay(cfg,streams))
    cfg=dict(cfg,features='motion32_mask_v3_anchor')
    folder=O/'tracking/F3_anchor'
    variant=infer(cfg,inputs(streams['motion']['rows']),folder,('motion',))
    changed=[]
    for i,(old,new) in enumerate(zip(streams['motion']['rows'],variant['motion']['rows'],strict=True)):
        if digest(old['tracking'])!=digest(new['tracking']):changed.append(i)
    report=replay(cfg,dict(variant,semantic=streams['semantic']))
    after=historical(report)
    if before['semantic_result']!=after['semantic_result']:raise ValueError('semantic baseline changed')
    out=O/'evaluation/F3_anchor'
    write(out/'replay.json',report)
    write(out/'report.json',dict(diagnostic_only=True,selected=False,parent='E26',cfg=cfg,code=sha(__file__),
        changed_branch='A only, current-box anchored flow',before=before,after=after,
        tracking_changed=changed,clips=len(report['rows']),baseline=baseline['checksum'],
        checksum=sha(folder/'motion.json'),peak_bytes=variant['motion']['peak_bytes'],seconds=variant['motion']['seconds']))
    print('tracking differences',changed)
    print(after['graded'])


if __name__=='__main__':run()
