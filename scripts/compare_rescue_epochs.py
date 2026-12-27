"""Run paired 10/20-epoch and seed comparisons using only development evidence for selection."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def command(args,log):
    with log.open('w') as f:
        subprocess.run([sys.executable,*map(str,args)],stdout=f,stderr=subprocess.STDOUT,check=True,cwd=ROOT)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('features','initial','config','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,2026])
    args=p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    report=[]
    for epochs in (10,20):
        for seed in args.seeds:
            d=(args.out/f'e{epochs}_s{seed}').resolve()
            d.mkdir()
            cfg=json.loads(args.config.read_text())
            for branch,field in [('surface','temporal'),('aerial','aerial_temporal')]:
                path=d/(branch+'.pth')
                command(['scripts/train_paired_motion.py','--device','cpu','--initial',args.initial.resolve(),
                         '--features',args.features.resolve(),'--out',path,'--epochs',epochs,'--seed',seed,
                         '--branch',branch]+(['--relative'] if branch=='aerial' else []),d/(branch+'.log'))
                cfg[field]=dict(path=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
                                sha256=sha256(path.read_bytes()).hexdigest())
            config=d/'policy.json'
            config.write_text(json.dumps(cfg,indent=2))
            command(['scripts/replay_graded.py','--validation-only','--calibrate','--config',config,
                     '--out',d/'dev.json'],d/'dev.log')
            dev=json.loads((d/'dev.json').read_text())
            cfg['graded']=dev['policy']
            (d/'selected.json').write_text(json.dumps(cfg,indent=2))
            report.append(dict(seed=seed,epochs=epochs,policy=dev['policy'],scores=dev['metrics']['val']))
            (args.out/'development.json').write_text(json.dumps(report,indent=2))
            print(epochs,seed,[(k,v['hits'],v['false_alerts']) for k,v in report[-1]['scores'].items()],flush=True)
    # Compare budgets by aggregate performance, never choose the luckiest seed.
    def key(n):
        scores=[r['scores'] for r in report if r['epochs']==n]
        return (all(s['red']['false_per_minute']<=1 for s in scores),
                sum(s['yellow']['hits'] for s in scores),sum(s['red']['hits'] for s in scores),
                -sum(s['red']['false_alerts'] for s in scores),-sum(s['yellow']['false_alerts'] for s in scores),-n)
    budget=max((10,20),key=key)
    winner=args.out/f'e{budget}_s{args.seeds[0]}'/'selected.json'
    (args.out/'selected.json').write_bytes(winner.read_bytes())
    print('development choice',budget,args.seeds[0],flush=True)
    command(['scripts/replay_graded.py','--config',(args.out/'selected.json').resolve(),
             '--out',(args.out/'regression.json').resolve()],args.out/'regression.log')


if __name__=='__main__':
    main()
