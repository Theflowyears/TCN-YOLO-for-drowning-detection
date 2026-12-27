"""E27 notification audit. No changes to raw events, observations or graded scores."""
from collections import Counter
from v3_decisions import O,read,write,notify,score
from run_v3 import sha


def main():
    parent=O/'evaluation/E26/replay.json'
    report=read(parent)
    counts=Counter()
    links=[]
    delivered=[]
    for i,r in enumerate(report['rows']):
        trace=r['graded']
        raw=list(trace['events'])
        red=[e for e in raw if e['level']=='red']
        previous=list(trace['deliveries'])
        notify(trace,r['fps'],continuous=True)
        if raw!=trace['events'] or red!=[e for e in trace['deliveries'] if e['level']=='red']:
            raise ValueError('changed raw events or red notifications')
        ids={e['event']:e for e in raw if e['level']=='yellow'}
        for link in trace['coalesced']:
            first,second=ids[link['kept']],ids[link['merged']]
            if not (first['frame']<second['frame']==link['frame'] and first in trace['deliveries']
                    and second not in trace['deliveries']):raise ValueError('invalid event link')
            links.append(dict(clip=i,**link))
        counts.update(raw_yellow=len(ids),before_yellow=len(previous)-len(red),
                      after_yellow=len(trace['deliveries'])-len(red),red=len(red))
        suppressed={l['merged'] for l in trace['coalesced']}
        events=[e for e in raw if e['level']!='yellow' or e['event'] not in suppressed]
        delivered.append(dict(r,graded=dict(trace,events=events)))
    labels=read('outputs/joint/maritime-waterborne-rescue-diagnostic.json')
    reference=read(O/'baseline/E14.json')
    for d,base in zip(labels,reference['rows'],strict=True):
        d['video_sha256']=base['video_sha256']
    original=score(report,labels)['graded']
    sent=score(dict(rows=delivered),labels)['graded']
    if original['red']!=sent['red']:raise ValueError('red change')
    result=dict(diagnostic_only=True,parent='E26',input_sha256=sha(parent),code=sha('scripts/v3_decisions.py'),
                clips=len(report['rows']),counts=counts,links=links)
    print(result)
    result.update(raw=original,delivered=sent,
                  same_hits_and_delays=sent['yellow']['matched_indices']==original['yellow']['matched_indices'])
    write(O/'evaluation/E27/scored.json',result)


if __name__=='__main__':main()
