"""Expand a prior YOLO list with distinct training-day frames, preserving the validation set."""
from pathlib import Path
import argparse
import json
import random
import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    index = args.index
    rows = [json.loads(s) for s in (index/'sources.jsonl').read_text().splitlines()]
    lookup = {r['path']:r for r in rows}
    prior = (index/'balanced.txt').read_text().splitlines()
    selected = [lookup[k] for k in prior]
    hashes = {r['sha256'] for r in selected}
    rng = random.Random(42)
    for positive, count in [(True,3600),(False,606)]:
        pool = [r for r in rows if r['source'].startswith('DJI_0915_') and
                bool(r['boxes']) == positive and r['sha256'] not in hashes]
        selected.extend(rng.sample(pool,count))
    if len({r['sha256'] for r in selected})!=len(selected) or len(selected)<2*len(prior):
        raise ValueError('duplicate or insufficient images')
    rng.shuffle(selected)
    args.out.mkdir(parents=True,exist_ok=False)
    train = args.out/'train.txt'
    train.write_text(''.join(r['path']+'\n' for r in selected))
    spec = yaml.safe_load((index/'balanced.yaml').read_text())
    spec.update(path=args.out.resolve().as_posix(),train=train.resolve().as_posix())
    (args.out/'data.yaml').write_text(yaml.safe_dump(spec))
    (args.out/'images.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in selected))
    print(len(prior),len(selected))


if __name__ == '__main__':
    main()
