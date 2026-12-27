"""Select a two-tier alert policy on development traces, then replay once for regression."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from drone_rescue.evaluation.graded import Policy, measure, transitions
from drone_rescue.data.manifest import source_group_identity


def grade(rows,policy):
    for row in rows:
        row['graded']=transitions(row['evidence'],row['fps'],row['frame_count'],policy)
    return {k:measure(rows,k) for k in ('yellow','red')}


def fit(dev):
    if not dev or any(r['split']!='val' for r in dev):
        raise ValueError('only validation rows may be used to fit the policy')
    trials=[]
    for suspect in (.52,.62,.72,.82,.85):
        for verified in (None,.45,.55,.65):
            if verified is not None and verified>=suspect:
                continue
            for votes in (2,3,4):
                for confirm in (.70,.75,.80,.85,.90,.92):
                    if confirm<=suspect:
                        continue
                    for credit in (2,3,5,7,10):
                        for raised_confirm in (None,.65,.75):
                            if raised_confirm is not None and raised_confirm>=confirm:
                                continue
                            policy=Policy(suspect=suspect,verified_suspect=verified,votes=votes,
                                          confirm=confirm,credit=credit,fast=4,
                                          raised_confirm=raised_confirm,raised_votes=3)
                            scores=grade(dev,policy)
                            y,r=scores['yellow'],scores['red']
                            if not y['events'] or not y['background_seconds']:
                                raise ValueError('development events and background required')
                            key=(r['false_per_minute']<=1,y['hits']+r['hits'],min(y['hits'],r['hits']),
                                 r['hits'],y['hits'],-r['false_alerts'],-y['false_alerts'],
                                 -r.get('duplicate',0),-y.get('duplicate',0),-(y['median_delay'] or 0),confirm)
                            trials.append((key,policy))
    return max(trials,key=lambda t:t[0])[1],len(trials)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('report','config','out'):
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    report=json.loads(args.report.read_text())
    if sha256(args.config.read_bytes()).hexdigest()!=report['config_sha256']:
        raise ValueError('wrong cache configuration')
    cfg=json.loads(args.config.read_text())
    traces=report.get('traces') or report['video_traces']
    ids=lambda k:{(name,val) for row in traces[k] for name,val in (
        ('group',source_group_identity(row['group'].lower())),('video',row['video_sha256']))}
    if ids('val') & ids('test'):
        raise ValueError('overlapping development and regression recordings')
    policy,count=fit(traces['val'])
    cfg['graded']=asdict(policy)
    args.out.mkdir(parents=True,exist_ok=False)
    dest=args.out/'policy.json'
    dest.write_text(json.dumps(cfg,indent=2))
    metrics={k:grade(traces[k],policy) for k in ('val','test')}
    out=dict(traces=traces,policy=asdict(policy),config_sha256=sha256(dest.read_bytes()).hexdigest(),
             diagnostic_only=True,source_report_sha256=sha256(args.report.read_bytes()).hexdigest(),
             review_scale=report.get('review_scale'),metrics=metrics,validation_trials=count)
    (args.out/'replay.json').write_text(json.dumps(out,allow_nan=False))
    print(out['policy'],count)
    for split,levels in metrics.items():
        print(split,[(k,m['hits'],m['false_alerts'],m.get('duplicate',0)) for k,m in levels.items()])


if __name__=='__main__':
    main()
