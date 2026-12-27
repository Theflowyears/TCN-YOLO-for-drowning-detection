"""Repeat inference from every saved control and intervention checkpoint."""
import statistics
from collections import defaultdict
import torch
import v3_dropout_transfer as exp
from v3_dropout_transfer import DEST,read,sha,dump,evaluate,metrics,split,WaterMotionStdKinTCN


def main():
    torch.set_num_threads(2)
    report=read(DEST/'report.json')
    cache=DEST/'inputs.pt'
    if (sha(cache)!=report['cache'] or report['code'][exp.__file__]!=sha(exp.__file__) or
            [r['seed'] for r in report['trials']]!=[42,123,2026]):
        raise ValueError('incomplete runs')
    saved=torch.load(cache,weights_only=True)
    if saved['key']!=report['code'] or set(saved['pools'][0])&set(saved['pools'][1]):
        raise ValueError('wrong mask lineage')
    rows=saved['rows']
    y=torch.tensor([r['endpoint']//2 for r in rows])
    names=['original_clean','original_gaps','augmented_clean','augmented_gaps']
    results=defaultdict(list)
    files={}
    seconds=0.
    for trial in report['trials']:
        by_arm=defaultdict(list)
        ids=defaultdict(list)
        for fold in trial['folds']:
            i=fold['fold']
            mode=fold['mode']
            seed=trial['seed']
            p=DEST/f'{mode}_{seed}_{i}.pt'
            if p.name in files or sha(p)!=fold['sha256']:
                raise ValueError('invalid checkpoint')
            files[p.name]=fold['sha256']
            state=torch.load(p,weights_only=True)
            seconds+=state['seconds']
            key=state['identity']
            tr,va=split(rows,i)
            selected=set(key['selected'])
            if (key['cache']!=report['cache'] or key['seed']!=seed or key['fold']!=i or
                    not selected<=set(tr) or len(selected)!=(round(.2*len(tr)) if mode=='augmented' else 0)):
                raise ValueError('wrong training indices')
            net=WaterMotionStdKinTCN(hidden_dim=24,layers=2,dilations=(1,2))
            net.load_state_dict(state['parameters'])
            ids[mode].extend(va)
            for suffix,j in [('clean',0),('gaps',2)]:
                by_arm[mode+'_'+suffix].append(evaluate(net,saved['data'][j],va))
        if ids['original']!=ids['augmented'] or sorted(ids['original'])!=[j for j,r in enumerate(rows) if r['endpoint'] in (0,2)]:
            raise ValueError('wrong evaluation coverage')
        for name in names:
            values=torch.cat(by_arm[name])
            for j,head in enumerate(['window','last']):
                verified=metrics(y[ids['original']],values[:,j])
                if verified!=trial['scores'][name][head]:
                    raise ValueError('replay mismatch')
                for k in ('ba','auc'):
                    results[name+'_'+head+'_'+k].append(verified[k])
    if len(files)!=30:
        raise ValueError('partial verification')
    summary={k:dict(mean=statistics.mean(v),std=statistics.stdev(v),worst=min(v)) for k,v in results.items()}
    dump(DEST/'verified.json',dict(diagnostic_only=True,approved_frames=0,blind=0,code=sha(__file__),
         report=sha(DEST/'report.json'),files=files,seconds=seconds,results=summary))
    print({k:round(v['mean'],5) for k,v in summary.items()})


if __name__=='__main__':
    main()
