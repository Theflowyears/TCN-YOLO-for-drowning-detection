"""Verify continuous K5/K9 records and compare the frozen aerial TCN on identical windows."""
from collections import Counter
import torch
import v3_mob_continuous as replay
from v3_mob_continuous import OUT, COLD, V, read, sha, dump, reduce_counts, ARMS, usable
from v3_mob_shift import analyze, CFG, load_tcn_checkpoint


def validate_pair(w,key):
    arm=w[key]
    if arm['reason']!='paired':
        if 'mask' in arm or 'x' in arm:
            raise ValueError('unusable history exported')
        return
    mask=arm['mask']
    if (len(arm['ids'])!=16 or usable(arm['ids'],w['times'])!='paired' or
        mask.tolist()!=[x is not None for x in arm['ids']] or
        mask.tolist()!=[x is not None for x in arm['boxes']] or
        arm['x'].shape!=(16,32) or not torch.isfinite(arm['x']).all() or arm['x'][~mask].count_nonzero()):
        raise ValueError('invalid pair or mask')


def verified_windows():
    report=read(OUT/'report.json')
    control=read(COLD/'report.json')
    if report['control']!=sha(COLD/'report.json') or report['code']!=sha(replay.__file__):
        raise ValueError('different control')
    refs={r['clip']:r['sha256'] for r in control['rows']}
    windows=[]
    records=[]
    seen=set()
    for row in report['rows']:
        clip=row['clip']
        path=OUT/(clip+'.pt')
        if sha(path)!=row['sha256'] or sha(COLD/(clip+'.json'))!=refs[clip]:
            raise ValueError('changed evidence')
        data=torch.load(path,weights_only=True)
        if (data['key']['control']!=refs.pop(clip) or data['key']['code']!=report['code']
                or not data['diagnostic_only'] or reduce_counts([data])!=row['metrics']):
            raise ValueError('replay provenance mismatch')
        records.append(data)
        for w in data['windows']:
            if len(w['frames'])!=16 or w['manual'].shape!=(16,32) or not torch.isfinite(w['manual']).all():
                raise ValueError('bad reference')
            for f in w['frames']:
                k=data['key']['source'],f
                if k in seen:
                    raise ValueError('repeated original')
                seen.add(k)
            for key in ARMS:
                validate_pair(w,key)
            windows.append(dict(w,clip=clip))
    if refs or len(seen)!=17472 or len(records)!=40 or reduce_counts(records)!=report['counts']:
        raise ValueError('incomplete replay')
    return windows


def main():
    torch.set_num_threads(2)
    windows=verified_windows()
    ref=read(CFG)['motion']['aerial']
    if sha(ref['path'])!=ref['sha256']:
        raise ValueError('changed aerial model')
    model,meta=load_tcn_checkpoint(ref['path'],'cpu')
    def score(group,key):
        pairs=[w for w in group if w[key]['reason']=='paired']
        result=analyze(model,meta['temperature'],pairs,key)
        result.pop('rows',None)
        return result
    common=[w for w in windows if all(w[k]['reason']=='paired' for k in ARMS)]
    report=dict(diagnostic_only=True,approved_frames=0,blind=0,code=sha(__file__),model=ref['sha256'],
                input=sha(OUT/'report.json'),head_order=['window','last'],common_pairs=len(common),
                common={k:score(common,k) for k in ARMS},available={k:score(windows,k) for k in ARMS},
                limitation='No role labels. Measures input drift and coverage only.')
    dump(V/'reports/continuous_audit.json',report)
    print(report)


if __name__=='__main__':
    main()
