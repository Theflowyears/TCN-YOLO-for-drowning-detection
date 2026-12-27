"""Bundle independently seeded models trained on identical YOLO tracks, preserving provenance."""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'src')]
from drone_rescue.temporal.tcn import MotionEnsemble, load_tcn_checkpoint
from scripts.historical_holdouts import sha


def bundle(paths, target, branch):
    members, meta = zip(*(load_tcn_checkpoint(path) for path in paths))
    keys = ('feature_profile','feature_dim','window','min_length','temperature','dilations',
            'initial_sha256','features_sha256','training_groups','motion_transform','branch','epochs')
    if (meta[0]['branch'] != branch or any('ensemble_size' in m for m in meta)
            or len({m['seed'] for m in meta}) != len(meta)
            or any(m[k] != meta[0][k] for k in keys for m in meta)):
        raise ValueError('expected distinct seeds on matching training inputs')
    config = {k:meta[0][k] for k in keys}
    config.update(seeds=[m['seed'] for m in meta],ensemble_size=len(meta),
                  member_sha256=[sha(p) for p in paths])
    net = MotionEnsemble(members).eval()
    torch.save(dict(config,state_dict=net.state_dict()),target)
    target.with_suffix('.json').write_text(json.dumps(config,indent=2))
    return dict(path=target.resolve().relative_to(ROOT).as_posix(),sha256=sha(target))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs',nargs='+',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    configs=[json.loads(p.read_text()) for p in args.configs]
    fields=('temporal','aerial_temporal')
    shared=[{k:v for k,v in c.items() if k not in fields} for c in configs]
    if not all(c == shared[0] for c in shared) or not shared[0]['cooperative']:
        raise ValueError('mismatched YOLO or policy configuration')
    cfg=shared[0]
    args.out.mkdir(parents=True,exist_ok=False)
    for field,branch in zip(fields,('surface','aerial')):
        paths=[ROOT/c[field]['path'] for c in configs]
        if not all(sha(path)==c[field]['sha256'] for path,c in zip(paths,configs)):
            raise ValueError('changed seed model')
        cfg[field]=bundle(paths,args.out/(branch+'.pth'),branch)
    (args.out/'heads.json').write_text(json.dumps(cfg,indent=2))


if __name__=='__main__':
    main()
