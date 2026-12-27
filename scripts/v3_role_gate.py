"""Enforce the crop audit in automatic-only motion pairing and training."""
import json

from v3_role_triage import REPORT,TEACHER,build,read,sha,filter_weak

REVIEW_SHA='114408f2c7d317c6f6d8472e8f408bb962bfe3f2a5e90cb7a9bfb7aee47d416c'
QUEUE=REPORT.with_name('window_review.json')


def checked():
    if not REPORT.exists() or sha(REPORT)!=REVIEW_SHA or read(REPORT)!=build():
        raise ValueError('missing or stale automatic crop audit, run auto-review --roles')
    return read(REPORT)


def automatic(view):
    report=checked()
    if not any(r['allow_weak'] and r['view']==view for r in report['rows']):
        raise ValueError(f'{view}: zero eligible automatic tracks after role, identity and crop checks')
    from v3_auto_review import automatic_frames
    return filter_weak(automatic_frames(view),report)


def review_queue(report):
    rows={r['track']:r for r in report['rows']}
    windows={w['window']:w for w in read(TEACHER/'dense/windows.json')['rows']}
    pending=[]
    excluded=[]
    for item in read(TEACHER/'dense/disposition.json')['rows']:
        if item['state']!='role_or_person_unconfirmed':
            continue
        r=rows[item['track']]
        w=windows[item['window']]
        if (item['source']!=r['source_sha256'] or w['track']!=item['track'] or
            w['source']!=item['source'] or w['window'] not in r['window_ids']):
            raise ValueError('misaligned review evidence')
        if r['crop_exclusion']:
            excluded.append(item['window'])
        else:
            pending.append(dict(window=item['window'],track=r['track'],source=r['source'],
                                source_sha256=r['source_sha256'],view=r['view'],frames=w['frame_ids'],
                                prediction_mask=w['mask'],reason=r['reason']))
    return dict(diagnostic_only=True,review_sha256=REVIEW_SHA,approved_frames=0,blind=0,
                removed_windows=excluded,remaining_windows=len(pending),
                remaining_tracks=len({r['track'] for r in pending}),
                remaining_sources=len({r['source_sha256'] for r in pending}),
                remaining_unique_frames=len({(r['source_sha256'],f) for r in pending for f in r['frames']}),
                rows=pending)


def files():
    if not REPORT.exists():
        return []
    if not QUEUE.exists() or review_queue(checked())!=read(QUEUE):
        raise ValueError('stale window review queue')
    return [REPORT,QUEUE]


if __name__=='__main__':
    result=review_queue(checked())
    if QUEUE.exists():
        if read(QUEUE)!=result:
            raise ValueError('different review queue')
    else:
        with QUEUE.open('x',encoding='utf8') as fp:
            json.dump(result,fp,indent=2)
    print({k:v for k,v in result.items() if k.startswith('remaining')})
