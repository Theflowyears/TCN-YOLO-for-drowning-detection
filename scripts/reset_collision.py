"""Cut registry collisions out of quarantined tracks. Retain evidence, never infer roles."""
from reset_fragments import ROOT,D,R,OUT,fragments
from collections import Counter,defaultdict
import hashlib,json

def read_rows(path):
    return map(json.loads,path.read_text(encoding='utf8').splitlines())

def main():
    target=ROOT/'registry/reset_collision'
    target.mkdir(exist_ok=True)
    collisions=defaultdict(lambda:defaultdict(set))
    for r in read_rows(ROOT/'registry/identity_overlap.jsonl'):
        for t in r['tracks']:
            for f in r['overlap_frames']:
                collisions[r['source_sha256'],t][f].update(set(r['tracks'])-{t})
    files=json.loads((D/'report.json').read_text())['files']
    jobs=defaultdict(list)
    for w in read_rows(R/'windows.jsonl'):
        if w['action']=='rebuild_track' and w['geometry']=='registry_overlap':
            jobs[w['source_sha256']].append(w)
    expected={r['window'] for r in read_rows(OUT/'windows.jsonl') if r['action']=='resolve_registry'}
    previous={(r['source'],x['frame']) for r in read_rows(OUT/'windows.jsonl') for part in r['parts'] for x in part}
    rows=[]
    unique=set()
    held=set()
    for h,group in sorted(jobs.items()):
        raw=(D/(h+'.json')).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=files[h]:raise ValueError('changed detection cache')
        data=json.loads(raw)
        obs=data['observations']
        owners=defaultdict(set)
        for tid,seq in obs.items():
            for r in seq:
                if r['detection']:owners[r['detection']['track_id']].add(tid)
        for w in group:
            t=w['track']
            conflicts=collisions[h,t]
            blocked={f:sorted(conflicts[f]) for f in w['frames'] if f in conflicts}
            if not blocked:raise ValueError('missing collision evidence')
            held.update((h,t,f) for f in blocked)
            seq={r['frame']:r for r in obs[t]}
            mask=[seq[f] if f not in blocked and f in seq else dict(frame=f,detection=None) for f in w['frames']]
            parts=list(fragments(mask,owners,data['key']['fps']))
            for part in parts:
                ff=[x['frame'] for x in part]
                if any(ff[0]<=f<=ff[-1] for f in blocked):raise ValueError('crossing')
                unique.update((h,f) for f in ff)
            rows.append(dict(window=w['window'],source=h,track=t,conflicts=blocked,parts=parts,
                             action='identity_review' if parts else 'relocalize',role=None,training=False))
    if len(rows)!=len(expected) or {r['window'] for r in rows}!=expected:raise ValueError('coverage')
    report=dict(windows=len(rows),blocked_person_frames=len(held),actions=Counter(r['action'] for r in rows),
                fragment_frames=len(unique),additional_unique_frames=len(unique-previous),
                combined_candidate_frames=len(previous|unique),approved=0)
    (target/'windows.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    (target/'summary.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':main()
