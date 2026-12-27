"""Cross-check the real trajectory, weak-start and resolution replays against common K5 windows."""
from collections import defaultdict
from v3_mob_shift import checked_windows,OUT,DEST,V,read,sha,dump
from v3_mob_weak import OUT as WEAK,score
from v3_mob_resolution import OUT as HIGH,aggregate,SIZES


def same_k5(w,r):
    if (r['first']!=w['frames'][0] or r['track']!=w['track'] or
            r['K5']['counts']!=w['K5']['counts'] or r['K5']['ids']!=w['K5']['tracks'] or
            r['K5']['reason']!=w['K5']['reason']):
        raise ValueError('inconsistent K5 replay')


def load(folder,raw):
    report=read(folder/'report.json')
    if len(report['rows'])!=40 or {r['clip'] for r in report['rows']}!=set(raw):
        raise ValueError('different clips')
    rows={}
    for r in report['rows']:
        clip=r['clip']
        file=folder/(clip+'.json')
        if sha(file)!=r['sha256']:raise ValueError('changed replay file')
        data=read(file)
        key=data['key']
        if (key.get('base',key.get('detections'))!=raw[clip] or
            any(sha(p)!=h for p,h in key.get('deps',key.get('dependencies')).items())):
            raise ValueError('changed inputs')
        rows[clip]=data
    return report,rows


def main():
    windows=checked_windows()
    by_clip=defaultdict(list)
    for w in windows:by_clip[w['clip']].append(w)
    inputs=read(DEST/'report.json')
    raw={r['clip']:r['digest'] for r in inputs['rows']}
    weak,tests=load(WEAK,raw)
    resolution,variants=load(HIGH,raw)
    matched=[]
    for name,group in tests.items():
        for w,r in zip(by_clip[name],group['windows'],strict=True):
            same_k5(w,r)
            matched.append(r)
        records=by_clip[name]
        if records:
            anchor=records[len(records)//2]
            result=variants[name]
            b=result['runs']['768']
            if (result['frames']!=anchor['frames'] or b['counts']!=anchor['K5']['counts']
                or b['reason']!=anchor['K5']['reason']):
                raise ValueError('different resolution baseline')
    if (score(matched)!=weak['counts'] or
        any(aggregate(variants.values(),size)!=resolution['results'][str(size)] for size in SIZES)):
        raise ValueError('different summary')
    report_paths=[p/'report.json' for p in (DEST,OUT,WEAK,HIGH)]
    report_paths.extend(V/'reports'/f'mob_{s}.json' for s in ('shift','attribution','anchor'))
    for p in report_paths[-3:]:
        if sha(OUT/'report.json') not in (read(p).get('source'),read(p).get('input')):
            raise ValueError('stale motion analysis')
    a,b=weak['counts']['K5'],weak['counts']['K8']
    failed=[key for key in ('idsw','fragments','mixed_tracks','unmatched') if b[key]>a[key]]
    if b['eligible']<=a['eligible']:failed.append('no eligibility gain')
    result=dict(diagnostic_only=True,approved_frames=0,blind=0,source_groups=1,
        identical_windows=len(matched),identical_resolution_baselines=sum(bool(v['frames']) for v in variants.values()),
        weak_start_regressions=failed,detector_seconds=sum(r['seconds'] for r in inputs['rows']),
        detector_peak_bytes=max(r['peak_bytes'] or 0 for r in inputs['rows']),
        evidence={p.relative_to(V).as_posix():sha(p) for p in report_paths})
    dump(V/'reports/mob_audit.json',result)
    print(result)


if __name__=='__main__':main()
