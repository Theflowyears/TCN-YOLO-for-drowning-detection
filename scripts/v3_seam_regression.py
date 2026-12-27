"""A-only seam proposal change with identical E25 semantic evidence."""
from v3_infer import CFG,O,read,inputs,infer,sha,write
from v3_decisions import replay,historical


def main():
    cfg=read(CFG)
    paths=dict(motion=O/'tracking/E19/motion.json',semantic=O/'tracking/E25_clock/semantic.json')
    baseline=read(O/'evaluation/E26/report.json')
    if any(sha(path)!=baseline['checksum'][k] for k,path in paths.items()):raise ValueError('changed cache')
    streams={k:read(p) for k,p in paths.items()}
    before=historical(replay(cfg,streams))
    cfg=dict(cfg,features='motion32_mask_v3_seams')
    folder=O/'tracking/K7_seam'
    variant=infer(cfg,inputs(streams['motion']['rows']),folder,('motion',))
    report=replay(cfg,dict(variant,semantic=streams['semantic']))
    after=historical(report)
    if before['semantic_result']!=after['semantic_result']:raise ValueError('semantic baseline changed')
    out=O/'evaluation/K7_seam'
    write(out/'replay.json',report)
    write(out/'report.json',dict(diagnostic_only=True,selected=False,parent='E26',cfg=cfg,code=sha(__file__),
        changed_branch='motion detector tile seam suppression',before=before,after=after,
        checksum=sha(folder/'motion.json'),peak_bytes=variant['motion']['peak_bytes'],seconds=variant['motion']['seconds']))
    print(after['graded'])


if __name__=='__main__':main()
