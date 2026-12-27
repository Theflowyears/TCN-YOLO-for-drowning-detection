"""Report paired E23b/E23c next-step probes. Never promote a behavior model here."""
import json,statistics
from run_v3 import O,read,sha
from v3_sources import dump

P=O/'pretraining'


def summarize():
    rows=[]
    reference=None
    for seed in (42,123,2026):
        current=P/'E23c'/str(seed)
        baseline=P/'E23b'/str(seed)
        report=read(current/'report.json')
        if report['seed']!=seed or report['extract_report_sha256']!=sha(P/'dvids_new/report.json'):
            raise ValueError('wrong seed or extraction')
        val=[]
        for a,b in zip(read(baseline/'report.json')['folds'],report['folds'],strict=True):
            i=a['fold']
            if i!=b['fold'] or a['validation_groups']!=b['validation_groups'] or a['validation']!=b['validation']:
                raise ValueError('unpaired folds')
            for d,f in [(baseline,a),(current,b)]:
                if sha(d/f'fold{i}.pt')!=f['input_sha256'] or sha(d/f'fold{i}.pth')!=f['checksum']:
                    raise ValueError('changed training artifact')
            val.append((i,a['validation_groups'],a['validation']))
        if len(val)!=5 or (reference is not None and val!=reference):raise ValueError('inconsistent folds')
        reference=val
        rows.append(dict(seed=seed,previous=report['previous_mae'],expanded=report['expanded_mae'],
                         delta=[r['expanded']-r['previous'] for r in report['folds']],
                         report_sha256=sha(current/'report.json')))
    prev=statistics.mean(r['previous'] for r in rows)
    after=statistics.mean(r['expanded'] for r in rows)
    deltas=[statistics.mean(col) for col in zip(*(r['delta'] for r in rows),strict=True)]
    return dict(diagnostic_only=True,classification_validated=False,default_changed=False,
                metric='standardized next-step MAE (lower is better)',mean_previous=prev,
                mean_expanded=after,relative_reduction=1-after/prev,
                expanded_seed_std=statistics.stdev(r['expanded'] for r in rows),
                improved_seeds=sum(r['expanded']<r['previous'] for r in rows),
                mean_delta_by_fold=deltas,improved_folds=sum(x<0 for x in deltas),seeds=rows)


if __name__=='__main__':
    summary=summarize()
    print(json.dumps(summary,allow_nan=False))
    dump(P/'E23c/summary.json',summary)
