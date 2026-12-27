"""Compare pool predictions with independent person and role evidence. Never assign truth."""
from collections import Counter
import json
from run_v3 import O,read,sha


def compare(row,index):
    votes=[]
    for obs in row['observations']:
        key=(row['track'],obs['frame'])
        entry=index.pop(key)
        if (entry['source_sha256']!=row['source_sha256'] or
            any(entry[k]!=v for k,v in obs.items() if k not in ('choice','similarity'))):
            raise ValueError('different crop or person evidence')
        scores=entry['probabilities']
        if len(scores)!=5 or not all(0<=p<=1 for p in scores):
            raise ValueError('invalid teacher output')
        if obs['competing']==1:
            votes.append('positive' if min(scores)>=.8 else 'negative' if max(scores)<=.2 else 'uncertain')
    state='inconclusive'
    if row['state'] in ('identity_conflict','competing_people') or any(x['competing']>1 for x in row['observations']):
        state='identity_excluded'
    elif len(votes)<3:
        state='insufficient_person'
    elif 'positive' in votes and 'negative' in votes:
        state='inconsistent'
    else:
        for label in ('positive','negative'):
            if votes.count(label)>=3:
                state=label
    return dict(track=row['track'],view=row['view'],prior=row['state'],pool=state,
                votes=votes,agreement=state in ('positive','negative') and row['state']=='weak_'+state)


def main():
    folder=O/'semantic/pool'
    a=O/'annotation/teacher/automatic.json'
    b=folder/'review_scores.jsonl'
    auto=read(a)
    if auto['inputs_sha256']!=sha(a.parent/'people.json') or auto['registry_sha256']!=sha(O/'registry/registry.sqlite'):
        raise ValueError('stale review')
    scores=[json.loads(line) for line in b.read_text().splitlines()]
    index={(x['track'],x['frame']):x for x in scores}
    if len(index)!=len(scores):raise ValueError('duplicate prediction')
    rows=[compare(r,index) for r in auto['rows'] if r['observations']]
    if index:raise ValueError('unmatched scores')
    summary=dict(diagnostic_only=True,tracks=len(rows),frames=len(scores),prior_sha256=sha(a),scores_sha256=sha(b),
                 counts=Counter(r['pool'] for r in rows),agreement=Counter(r['pool'] for r in rows if r['agreement']),
                 supervised=0,blind=0)
    print(summary)
    (folder/'crosscheck.json').write_text(json.dumps(dict(**summary,rows=rows),indent=2))


if __name__=='__main__':main()
