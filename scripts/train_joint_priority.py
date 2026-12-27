"""Train both motion branches, select fusion only on development, retain a fixed comparison."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from hashlib import file_digest

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def invoke(script, args, log):
    with log.open('w') as stream:
        subprocess.run([sys.executable, '-u', str(ROOT/'scripts'/script), *map(str,args)],
                       cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('config','initial','features','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--seed',type=int,default=42)
    args = p.parse_args()
    dest = args.out.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    cfg = json.loads(args.config.read_text())
    if not cfg['cooperative'] or not cfg['review_weights']:
        raise ValueError('reviewed joint configuration required')
    for name,kind in [('temporal','surface'),('aerial_temporal','aerial')]:
        path = dest/(kind+'.pth')
        invoke('train_paired_motion.py',['--features',args.features.resolve(),'--initial',args.initial.resolve(),
               '--branch',kind,'--relative','--out',path,'--device','cpu','--epochs',args.epochs,'--seed',args.seed],dest/(kind+'.log'))
        cfg[name]=dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path))
    results = []
    for mode,weight in [('legacy',None),('half',.5),('priority',.85)]:
        cfg['temporal_weight'] = weight
        file = dest/(mode+'.json')
        file.write_text(json.dumps(cfg,indent=2))
        dev = dest/(mode+'_dev.json')
        invoke('replay_graded.py',['--config',file,'--out',dev,'--validation-only','--calibrate'],
               dest/(mode+'_dev.log'))
        r = json.loads(dev.read_text())
        y,b = [r['metrics']['val'][k] for k in ('yellow','red')]
        rank = (b['false_per_minute']<=1,b['hits'],y['hits'],-b['false_alerts'],-y['false_alerts'],
                -b.get('duplicate',0),-y.get('duplicate',0),weight or 0)
        results.append(dict(mode=mode,weight=weight,rank=rank,policy=r['policy'],metrics=r['metrics']['val']))
        print(mode,rank,flush=True)
    best = max(results,key=lambda r:r['rank'])
    (dest/'selection.json').write_text(json.dumps(results,indent=2))
    cfg['graded'] = best['policy']
    cfg['temporal_weight'] = best['weight']
    (dest/'selected.json').write_text(json.dumps(cfg,indent=2))
    for name in ('legacy','priority','selected'):
        invoke('replay_graded.py',['--config',dest/(name+'.json'),'--out',dest/(name+'_result.json')],
               dest/(name+'_result.log'))
    print('selected',best['mode'],flush=True)


if __name__=='__main__':
    main()
