"""Recover within-person fragments for further review, with no supervision or pseudo labels."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib,json

ROOT=Path(__file__).resolve().parents[1]/'outputs/experiments/dual_v3'
D=ROOT/'annotation/teacher/dense'
R=ROOT/'registry/reset_history'
OUT=ROOT/'registry/reset_fragments'

def fragments(rows,owners,fps):
    if not 0<fps<1000:raise ValueError('fps')
    current=[]
    for r in rows:
        d=r['detection']
        if not d or r['reason']!='matched' or d['ambiguous'] or len(owners[d['track_id']])!=1:
            if len(current)>=3:yield current
            current=[]
            continue
        if current and (d['track_id']!=current[-1]['id'] or not 0<(r['frame']-current[-1]['frame'])/fps<=.4):
            if len(current)>=3:yield current
            current=[]
        current.append(dict(frame=r['frame'],box=d['box'],id=d['track_id'],confidence=d['confidence']))
    if len(current)>=3:yield current

def main():
    files=json.loads((D/'report.json').read_text())['files']
    allrows=list(map(json.loads,(R/'windows.jsonl').read_text().splitlines()))
    targets=defaultdict(list)
    for w in allrows:
        if w['action']=='rebuild_track':targets[w['source_sha256']].append(w)
    result=[]
    frames=set()
    for h,jobs in sorted(targets.items()):
        raw=(D/(h+'.json')).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=files[h]:raise ValueError(h)
        data=json.loads(raw)
        obs=data['observations']
        owners=defaultdict(set)
        for t,seq in obs.items():
            for r in seq:
                if r['detection']:owners[r['detection']['track_id']].add(t)
        for w in jobs:
            seq={x['frame']:x for x in obs.get(w['track'],[])}
            rows=[seq.get(f,dict(frame=f,detection=None)) for f in w['frames']]
            parts=[] if w['geometry']=='registry_overlap' else list(fragments(rows,owners,data['key']['fps']))
            for part in parts:frames.update((h,x['frame']) for x in part)
            result.append(dict(source=h,window=w['window'],track=w['track'],view=w['view'],reason=w['geometry'],parts=parts,
                               action='verify_identity_and_role' if parts else 'resolve_registry' if w['geometry']=='registry_overlap' else 'relocalize',training=False))
    if not result or len(result)!=len({r['window'] for r in result}):raise ValueError('invalid window coverage')
    report=dict(total=len(result),actions=Counter(r['action'] for r in result),unique_candidate_frames=len(frames),
                lengths=Counter(len(p) for r in result for p in r['parts']),approved=0)
    OUT.mkdir(exist_ok=True)
    (OUT/'windows.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in result))
    (OUT/'summary.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':main()
