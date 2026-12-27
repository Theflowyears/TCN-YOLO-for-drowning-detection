"""Reconcile verified partial extraction ledgers after interruption without changing training inputs."""
from collections import Counter
from v3_extra_motion import SOURCE,DEST,O,sha,read
from v3_extra_water import load_windows,validate,cache_key
from v3_sources import dump


def merge(reports):
    found={}
    owners={}
    for report in reports:
        for item in report['rows']:
            uid=item['uid']
            if found.setdefault(uid,item)!=item or owners.setdefault(item['sha256'],uid)!=uid:
                raise ValueError('conflicting UID or duplicate original')
    return found


def main():
    source=read(SOURCE/'manifest.json')
    active={x['url'].split('/')[4]:x for x in source if x['status']=='pending_review'}
    ledgers=[O/'reports/extra_21_snapshot.json',DEST/'report.json']
    rows=merge([read(p) for p in ledgers if p.exists()])
    evidence=[]
    counts=Counter()
    for uid,item in sorted(rows.items()):
        if uid not in active or active[uid]['sha256']!=item['sha256']:raise ValueError('unknown acquisition')
        _,windows=load_windows(item)
        p=DEST/'water'/(uid+'.json')
        c=None
        if p.is_file():
            cache=read(p)
            if cache['key']!=cache_key(item):raise ValueError('changed teacher or extraction')
            validate(cache['rows'],windows)
            c=Counter(r['context'] for r in cache['rows'])
            counts.update(c)
        evidence.append(dict(uid=uid,source=item['sha256'],windows=len(windows),screening=c))
    result=dict(diagnostic_only=True,supervised=0,blind=0,downloaded=len(active),processed=len(rows),
                pending=sorted(set(active)-set(rows)),unique_frames=sum(r['windows'] for r in evidence)*16,
                screened=sum(r['screening'] is not None for r in evidence),counts=counts,
                screened_water_frames=counts['consistent_water']*16)
    print(result)
    dump(DEST/'verified_inventory.json',dict(**result,rows=evidence))


if __name__=='__main__':main()
