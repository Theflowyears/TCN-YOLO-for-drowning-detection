"""Reconcile immutable V3 diagnostic artifacts without selecting a strategy."""
import json
from pathlib import Path
from statistics import mean,pstdev
import torch
from run_v3 import O, CFG, read, sha


def summarize():
    folder=O/'pretraining'
    inputs=folder/'diagnostic_inputs.pt'
    data=torch.load(inputs,weights_only=True,map_location='cpu')
    sets={'train':set(),'validation':set()}
    for h,fs,g in zip(data['sources'],data['frames'],data['clips'],strict=True):
        sets['validation' if g in data['validation_groups'] else 'train'].update((h,f) for f in fs)
    if sets['train'] & sets['validation']:
        raise ValueError('validation contamination')
    registered={r['id']:r['source_sha256'] for r in map(json.loads,(O/'registry/tracks.jsonl').read_text().splitlines())}
    original={(registered[r['track']],r['frame']) for r in map(json.loads,(O/'registry/frames.jsonl').read_text().splitlines())}
    candidates=[]
    for base in (folder,folder/'mob'):
        rows=map(json.loads,(base/'candidate_windows.jsonl').read_text().splitlines())
        keys={(r['sha256'],f) for r in rows for f in r['frames']}
        if keys & original or any(keys & k for k in candidates):
            raise ValueError('source frame reuse')
        candidates.append(keys)
    if not sets['train']|sets['validation'] <= candidates[0]:
        raise ValueError('unregistered pretraining data')
    trials=[]
    for seed in (42,123,2026):
        p=folder/('E23.pth' if seed==42 else 'E23_'+str(seed)+'.pth')
        d=torch.load(p,weights_only=True,map_location='cpu')
        m=read(p.with_suffix('.json'))
        if (not d['diagnostic_only'] or d['data_sha256']!=sha(inputs) or
            set(d['train_groups']) & set(d['validation_groups']) or m['seed']!=seed or
            d['loss']!=m['best'] or d['validation_groups']!=data['validation_groups']):
            raise ValueError('invalid diagnostic pretraining record')
        trials.append(dict(seed=seed,initial=m['initial_loss'],best=m['best'],sha256=sha(p)))
    losses=[r['best'] for r in trials]
    results=dict(diagnostic_only=True,pretraining=dict(trials=trials,mean=mean(losses),
        std=pstdev(losses),worst=max(losses),unique_frames={k:len(v) for k,v in sets.items()},
        candidate_frames=sum(map(len,candidates)),approved=0,inputs_sha256=sha(inputs)))
    timings={}
    for folder in (O/'tracking/E19',O/'evaluation/cpu'):
        for k in ('motion','semantic'):
            p=folder/(k+'.json')
            stream=read(p)
            for i,r in enumerate(stream['rows']):
                part=read(folder/'parts'/f'{k}-{i}.json')
                if part['key']!=stream['key'] or part['row']!=r:raise ValueError('partial cache conflict')
            timings[folder.name+'_'+k]=dict(seconds=stream['seconds'],peak_gpu_bytes=stream['peak_bytes'],
                clips=len(stream['rows']),device=stream['device'],sha256=sha(p),key=stream['key'],
                frames=sum(r['frame_count'] for r in stream['rows']))
    results['performance']=timings
    results['policy']=read(CFG)['policy']
    results['config_sha256']=sha(CFG)
    results['recheck']=read(O/'evaluation/rechecked.json')['recheck']['verdicts']
    for file,artifact in [('E19','historical'),('controls','controls')]:
        if read(O/'evaluation'/f'{file}.json')!=read(O/'evaluation/control_check'/f'{artifact}.json'):
            raise ValueError('inconsistent replay')
    results['regression']=read(O/'evaluation/E19.json')['graded']
    results['controls']=read(O/'evaluation/controls.json')
    results['blind_deficit']=dict(events=30,groups=10,background_seconds=18000)
    results['tracking_deficit']=read(O/'tracking/development_candidates.json')['missing']
    results['policy_search_attempts']=0
    results['code']={p.name:sha(p) for p in sorted(Path('scripts').glob('*v3*.py'))}
    dest=O/'reports/evidence.json'
    dest.write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf8')
    print(results['pretraining'],timings)


if __name__=='__main__':
    summarize()
