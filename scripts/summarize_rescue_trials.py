"""Create a reproducible, diagnostic-only comparison table from local alert histories."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from scripts.assess_graded import compare
from drone_rescue.evaluation.graded import measure


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--quota',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    d=args.run
    quota=json.loads(args.quota.read_text())
    models=['graded','median','local2','comparison8','comparison16','comparison32','comparison123',
            'comparison2026','pool16/replay','epochs/regression','detector_only_result',
            'combined_result','calibrated/replay','detector_s_result','filtered16/replay','filtered16/epochs/regression',
            'aligned_replay','filtered16/calibrated/replay']
    records=[]
    summary={'diagnostic_only':True,'quota':quota,'artifacts':{},'detectors':{},'reports':{},'absent':[]}
    reference=json.loads((d/'graded.json').read_text())
    for name in models:
        source=d/(name+'.json')
        if not source.is_file():
            summary['absent'].append(name)
            continue
        report=json.loads(source.read_text())
        traces=report.get('traces') or report['video_traces']
        result={'policy':report['policy'],'sha256':digest(source),'config_sha256':report['config_sha256']}
        result['pre_history_filter'] = name.startswith(('comparison','epochs/', 'pool16/')) or name in ('combined_result','calibrated/replay')
        for split in ('val','test'):
            result[split]={}
            for level in ('yellow','red'):
                score=measure(traces[split],level)
                result[split][level]=score
                row=dict(model=name,split=split,level=level,clips=len(traces[split]),
                         pre_history_filter=result['pre_history_filter'])
                for k in ('events','hits','recall','notifications','false_alerts','wrong_target','outside',
                          'duplicate','missing','background_seconds','false_per_minute','track_seconds',
                          'notifications_per_hour','median_delay','p90_delay'):
                    row[k]=score.get(k,0)
                records.append(row)
        pair=compare(reference,report,quota)
        result.update(event_pairs=pair['event_pairs'],blockers=pair['blockers'],
                      red_delta=pair['red_recall_difference'],red_delay_delta=pair['median_paired_delay_change'])
        summary['reports'][name]=result
        print(name,[(v['hits'],v['false_alerts'],v.get('duplicate',0)) for v in result['test'].values()])
    for name in ['locator','balanced','balanced_s']:
        path=d/name/'detector/results.csv'
        if not path.exists():
            continue
        with path.open() as f:
            rows=[{k.strip():float(v) for k,v in row.items()} for row in csv.DictReader(f)]
        summary['detectors'][name]=dict(epochs=len(rows),final=rows[-1],
            best_map5095=max(rows,key=lambda r:r['metrics/mAP50-95(B)']))
        log=d/name/'resources.log'
        if log.exists():
            lines=[r.split() for r in log.read_text().splitlines() if r.strip()]
            summary['detectors'][name]['resources']=dict(samples=len(lines),
                min_free_vram_gib=min(float(r[2]) for r in lines),min_free_ram_gib=min(float(r[3]) for r in lines),
                duty_counts=dict(Counter(r[4] for r in lines)))
    for file in sorted(d.rglob('*')):
        if file.is_file() and (file.suffix in ('.pth','.pt','.yaml') or file.name in ('sources.jsonl','frames.jsonl','windows.jsonl','balanced.txt','results.csv','review.jsonl','sources.json','history.json','screen_final.json','aligned.json')):
            summary['artifacts'][file.relative_to(d).as_posix()]=digest(file)
    summary['code']={p.relative_to(ROOT).as_posix():digest(p) for folder in ('scripts','src','tests','web-ui/js')
                     for p in (ROOT/folder).rglob('*') if p.suffix in ('.py','.cjs','.js','.html')}
    with (args.out/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
