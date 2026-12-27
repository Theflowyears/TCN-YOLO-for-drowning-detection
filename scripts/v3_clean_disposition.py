"""Join dense, wide and fixture evidence. Export a deny-by-default quarantine ledger."""
from collections import Counter
import json
from v3_auto_review import OUT,R,rows,read,sha
from v3_sources import dump
from v3_fixture_review import classify
from v3_pair import iou


def decide(window,fixture,wide):
    if fixture=='quarantine_fixture':
        return 'reject_fixture'
    if window['reason']!='geometry_only':
        return window['reason']
    if fixture is not None:
        return 'unresolved_control'
    if wide not in ('weak_positive','weak_negative'):
        return 'role_or_person_unconfirmed'
    return 'weak_only'


def geometric_overlap(observations,targets):
    counts=Counter()
    for r in observations:
        if r['match']!='stable' or not r['valid_motion'] or not r['valid_semantic']:
            continue
        counts['stable']+=1
        candidates=targets.get(r['frame'],[])
        if not candidates:
            continue
        counts['comparable']+=1
        if any(min(iou(r['box'],b),iou(r['partner_box'],b))>=.30 for b in candidates):
            counts['both_on_fixture']+=1
            counts['person_supported']+=int(r['verified'])
    return counts


def run():
    dense=OUT/'dense'
    windows=read(dense/'windows.json')
    fixture=read(OUT/'fixtures.json')
    wide=read(OUT/'context.json')
    inputs=[dense/'windows.json',dense/'progress.json',OUT/'context.json',OUT/'fixtures.json',
            R/'windows.jsonl',R/'frames.jsonl',R/'tracks.jsonl',R/'registry.sqlite']
    digests={p.name:sha(p) for p in inputs}
    if (windows['inputs']!=digests['progress.json'] or windows['windows']!=digests['windows.jsonl']
            or fixture['windows_index']!=windows['windows'] or fixture['wide']!=digests['context.json']
            or fixture['registry']!=digests['registry.sqlite'] or fixture['baseline']!=sha(OUT/'automatic.json')):
        raise ValueError('stale review evidence')
    context={r['track']:r for r in wide['records']}
    states={}
    for r in fixture['rows']:
        k=r['track']
        if k in states or context[k]['source_sha256']!=r['source_sha256']:
            raise ValueError('wrong control identity')
        states[k]=classify(r['scores'],context[k]['observations'])
        if states[k]!=r['state']:
            raise ValueError('inconsistent fixture decision')
        for x in r['evidence']:
            if sha(OUT/'crops'/x['file'])!=x['sha256']:
                raise ValueError('crop evidence changed')
    tracks={r['id']:r for r in rows('tracks') if r['origin']=='auto'}
    if set(states)!={k for k,t in tracks.items() if t['batch']=='R04'}:
        raise ValueError('missing controls')
    candidates={r['id']:r for r in rows('windows') if r['track'] in tracks}
    ledger=[]
    unique=set()
    for w in windows['rows']:
        k=w['track']
        src=tracks[k]['source_sha256']
        orig=candidates.pop(w['window'])
        if (orig['track']!=k or src!=w['source'] or src!=context[k]['source_sha256']
                or json.loads(orig['frame_ids'])!=w['frame_ids']):
            raise ValueError('window identity mismatch')
        status=decide(w,states.get(k),context[k]['state'])
        if status=='reject_fixture':
            unique.update((src,f) for f in w['frame_ids'])
        ledger.append(dict(window=w['window'],track=k,source=src,geometry=w['reason'],state=status,
                           allowed_supervised=False,allowed_blind=False))
    if candidates or len(unique)!=fixture['isolated_unique_frames']:
        raise ValueError('incomplete disposition')
    target={}
    for f in rows('frames'):
        if states.get(f['track'])=='quarantine_fixture':
            h=tracks[f['track']]['source_sha256']
            target.setdefault(h,{}).setdefault(f['frame'],[]).append(json.loads(f['box']))
    swim=OUT.parents[1]/'tracking/swim2_retrack'
    matches={}
    if (swim/'report.json').exists():
        for r in read(swim/'report.json')['rows']:
            h=r['source']
            path=swim/h/'joint.json'
            if sha(path)!=r['checksums']['joint']:
                raise ValueError('different joint trace')
            digests[h]=sha(path)
            data=read(path)
            if data['video_sha256']!=h or data['start_frame']!=0:
                raise ValueError('wrong video timeline')
            matches[h]=geometric_overlap(data['graded']['observations'],target.get(h,{}))
    if any(sha(p)!=digests[p.name] for p in inputs):
        raise ValueError('evidence changed during audit')
    result=dict(diagnostic_only=True,blind=0,approved_frames=0,complete=windows['complete'],
                inputs=digests,code=sha(__file__),tracks=len(tracks),windows=len(ledger),
                states=Counter(r['state'] for r in ledger),fixture_original_frames=len(unique),
                joint_fixture_overlap=matches,rows=ledger)
    dump(dense/'disposition.json',result)
    print(result['states'],matches)


if __name__=='__main__':
    run()
