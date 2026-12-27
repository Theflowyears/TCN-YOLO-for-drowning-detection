"""Report sensitivity to known SeaDronesSee exposure. No subset is certified independent."""
from collections import Counter
from v3_mot_tracking import DEST,OUT,sha,read,dump,summary
from v3_mot_resolution import FOLDER


def partitions(clips,overlap):
    by_id={r['id']:r['matches'].get('v2_train') for r in overlap}
    ids=[r['id'] for c in clips for r in c['frames']]
    if len(by_id)!=len(overlap) or len(set(ids))!=len(ids) or set(ids)!=set(by_id):
        raise ValueError('wrong exposure inventory')
    days={str(c['video']):c['day'] for c in clips}
    if len(days)!=len(clips):raise ValueError('duplicate video')
    flags={}
    for clip in clips:
        matches=[by_id[f['id']] for f in clip['frames'] if by_id[f['id']]]
        flags[str(clip['video'])]=dict(exact=sum(m['exact'] for m in matches),similar=len(matches))
    result={'all':sorted(days)}
    for mode in ('exact','similar'):
        exposed={k for k,m in flags.items() if m[mode]}
        affected={days[k] for k in exposed}
        result[mode+'_video']=sorted(set(days)-exposed)
        result[mode+'_day']=sorted(k for k,d in days.items() if d not in affected)
    return flags,result


def aggregate(records,ids):
    subset=[r for r in records if r['uid'] in ids]
    if not subset:return None
    scores={}
    for name in ('old','new'):
        counts=sum((Counter(r[name]) for r in subset),Counter())
        scores[name]=dict(summary(counts),false_locations=counts['pred']-counts['hits'])
    if scores['old']['truth']!=scores['new']['truth']:raise ValueError('unpaired comparison')
    scores['changes']=sum((Counter(r.get('changes',{})) for r in subset),Counter())
    return scores


def influence(records,days):
    if len(records)!=len(days) or {r['uid'] for r in records}!=set(days):
        raise ValueError('incomplete sensitivity cohort')
    def delta(ids):
        scores=aggregate(records,ids)
        return {k:scores['new'][k]-scores['old'][k] for k in ('idf1','recall','idsw','fragments')}
    return dict(by_video={k:delta({k}) for k in days},
                omit_video={k:delta(set(days)-{k}) for k in days},
                omit_day={day:delta({k for k,d in days.items() if d!=day}) for day in sorted(set(days.values()))})


def run():
    pilot=read(DEST/'pilot.json')
    overlap=read(DEST/'overlap.json')
    report=read(OUT/'report.json')
    if (report['manifest']!=sha(DEST/'pilot.json') or overlap['source']!=report['manifest']
        or read(OUT/'verified.json')['source']!=sha(OUT/'report.json')):
        raise ValueError('stale evidence')
    flags,groups=partitions(pilot['clips'],overlap['rows'])
    if set(flags)!=set(report['clips']):raise ValueError('clip mismatch')
    rows=[]
    for uid,c in report['clips'].items():
        for branch,item in c['arms'].items():
            rows.append(dict(uid=uid,branch=branch,old=item['counts']['K0'],new=item['counts']['K5']))
    details={}
    extra=FOLDER/'progress.json'
    if extra.exists():
        exp=read(extra)
        if exp['source']!=sha(OUT/'report.json'):raise ValueError('resolution control')
        for row in exp['rows']:
            path=FOLDER/f"{row['uid']}_{row['branch']}.json"
            if (sha(path)!=row['digest'] or row['new']!=read(path)['counts']['K5']
               or row['old']!=report['clips'][row['uid']]['arms'][row['branch']]['counts']['K5']):
                raise ValueError('incorrect paired results')
        if len(exp['rows'])==2*len(flags):
            details['resolution_source']=sha(extra)
    for key,ids in groups.items():
        item=dict(videos=ids,tracking={})
        for branch in ('motion','semantic'):
            item['tracking'][branch]=aggregate([r for r in rows if r['branch']==branch],ids)
            if extra.exists():
                records=[r for r in exp['rows'] if r['branch']==branch]
                if sorted(r['uid'] for r in records)==groups['all']:
                    item.setdefault('resolution',{})[branch]=aggregate(records,ids)
        details[key]=item
    sensitivity={}
    if extra.exists() and len(exp['rows'])==2*len(flags):
        days={str(c['video']):c['day'] for c in pilot['clips']}
        for branch in ('motion','semantic'):
            sensitivity[branch]=influence([r for r in exp['rows'] if r['branch']==branch],days)
    dump(OUT/'exposure.json',dict(code=sha(__file__),source=sha(OUT/'report.json'),overlap=sha(DEST/'overlap.json'),
         sensitivity=sensitivity,
         flags=flags,groups=details,diagnostic_only=True,approved_frames=0,blind=0))
    for k,ids in groups.items():
        print(k,len(ids),[(name,round(v['old']['idf1'],4),round(v['new']['idf1'],4)) for name,v in
                          details[k]['tracking'].items() if v])


if __name__=='__main__':
    run()
