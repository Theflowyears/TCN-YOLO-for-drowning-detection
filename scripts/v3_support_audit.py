"""Separate current person review from temporal support and cross-system evidence."""
from collections import Counter,defaultdict
from v3_infer import O,read,sha,digest
from v3_sources import dump
from drone_rescue.inference.cooperation import TemporalPriorityGate


def count(row,trace):
    gates=defaultdict(lambda:TemporalPriorityGate(.18,.85))
    obs={(r['frame'],r['motion_id']):r for r in trace if r['motion_id'] is not None}
    counts=Counter()
    for e in row['evidence']:
        gate=gates[e['track']]
        first=not gate.history or e['time']-gate.history[-1][0]>.400001
        result=gate.update(e['time'],e['box'],e['confidence'],e['window'],e['latest'],verified=e['verified'])
        if result.reason!=e['reason'] or abs(result.reliability-e['reliability'])>1e-5:
            raise ValueError('support replay differs')
        r=obs[e['frame'],e['track']]
        counts['scored']+=1
        counts['new_history']+=int(first)
        if not e['verified']:
            counts['review_negative']+=1
            continue
        counts['current_person']+=1
        counts[result.reason]+=1
        if result.reason=='unconfirmed':
            counts['under_three_scored']+=int(len(gate.history)<3)
        if result.reason=='supported':
            counts['also_video']+=int(r['valid_semantic'] and r['match']=='stable')
            counts['high_action']+=int(e['action']>=.85)
    return counts


def main():
    folder=O/'tracking/swim2_retrack'
    report=read(folder/'report.json')
    records=[]
    total=Counter()
    for clip in report['rows']:
        paths={k:folder/clip['source']/(k+'.json') for k in ('motion','joint')}
        if any(sha(p)!=clip['checksums'][k] for k,p in paths.items()):
            raise ValueError('changed input')
        data=read(paths['motion'])
        if digest(data['rows'])!=data['checksum']:
            raise ValueError('incorrect motion evidence')
        c=count(data['rows'][0],read(paths['joint'])['graded']['observations'])
        records.append(dict(source=clip['source'],counts=c))
        total.update(c)
    dump(O/'reports/swim2_support.json',dict(diagnostic_only=True,code=sha(__file__),
         source=sha(folder/'report.json'),clips=len(records),counts=total,rows=records))
    print(total)


if __name__=='__main__':
    main()
