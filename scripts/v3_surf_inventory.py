"""Count independently supported additional K5 windows after removing E23h exposures."""
from collections import Counter
import torch
from v3_surf_person import BASE,DEST,OUT,ROOT,read,dump,sha,load,assess,boxes,compare
from run_v3 import O


def prior():
    folder=O/'pretraining/E23h'
    summary=folder/'summary.json'
    report=read(summary)
    plan=read(folder/'plan.json')
    if (sha(summary)!=read(folder/'verified.json')['report'] or report['plan']!=sha(folder/'plan.json')
            or len(report['trials'])!=3):
        raise ValueError('stale pretraining evidence')
    seen=set()
    for trial in report['trials']:
        frames=set()
        for r in trial['folds']:
            path=folder/str(trial['seed'])/f"fold{r['fold']}.pt"
            if sha(path)!=r['input_sha256']:raise ValueError('changed split')
            pack=torch.load(path,weights_only=True)
            for h,ids in zip(pack['sources'],pack['frames'],strict=True):
                frames.update((h,f) for f in ids)
        if len(frames)!=plan['frames'] or (seen and seen!=frames):raise ValueError('unexpected cohort')
        seen=frames
    return seen,sha(summary)


def select(arms,h,used):
    # The medium arm is the candidate. Do not splice partial windows from the control.
    totals=Counter()
    fresh=[]
    for w in arms[1]:
        indices={(h,f) for f in w['frames']}
        if len(indices)!=16:raise ValueError('invalid window length')
        totals['previous_frames']+=len(indices&used)
        if not w['supported_window']:
            totals['unsupported']+=1
        elif indices&used:
            totals['overlap']+=1
        else:
            totals['additional']+=1
            fresh.append(w)
    return totals,fresh


def run():
    path=OUT/'report.json'
    report=read(path)
    if (report['source']!=sha(DEST/'report.json') or report['code']!=sha(ROOT/'scripts/v3_surf_person.py')
            or read(DEST/'report.json')['control']!=sha(BASE/'report.json')):
        raise ValueError('changed localization audit')
    used,parent=prior()
    records={r['uid']:r for r in report['rows']}
    total=Counter()
    counts=Counter()
    rows=[]
    fresh=set()
    for a,b in zip(read(BASE/'report.json')['rows'],read(DEST/'report.json')['rows'],strict=True):
        if not (b['new'] or b['old']):continue
        uid=b['uid']
        if a['uid']!=uid or a['sha256']!=b['sha256']:raise ValueError('source mismatch')
        rec=records.pop(uid)
        cache=OUT/(uid+'.json')
        if sha(cache)!=rec['cache']:raise ValueError('changed evidence')
        old,new=load(BASE,a),load(DEST,b)
        people=read(cache)['people']
        arms=[assess(old,boxes(new),people),assess(new,boxes(old),people)]
        if arms!=[rec['old'],rec['new']]:raise ValueError('failed to reproduce review')
        accepted=[{f for w in arm if w['supported_window'] for f in w['frames']} for arm in arms]
        total.update(compare(*accepted))
        h=b['sha256']
        c,extra=select(arms,h,used)
        counts.update(c)
        for w in extra:
            fresh.update((h,f) for f in w['frames'])
        rows.append(dict(uid=uid,sha256=h,already_seen=any(s==h for s,f in used),counts=c,
                         additional=extra,digest=b['digest']))
    if (records or total!=report['checked'] or len(fresh)!=16*counts['additional'] or used&fresh):
        raise ValueError('frame accounting')
    result=dict(diagnostic_only=True,approved_frames=0,blind=0,source=sha(path),pretraining=parent,
                counts=counts,additional_frames=len(fresh),rows=rows,code=sha(__file__))
    dump(OUT/'inventory.json',result)
    print(counts,len(fresh))


if __name__=='__main__':
    run()
