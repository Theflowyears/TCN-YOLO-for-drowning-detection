"""Retain complete cached prediction windows from the reviewed, non-holdout recordings."""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.historical_holdouts import protection, sha


def select_windows(data, sources):
    allowed = {(s['sha256'], s['group'], s['view'], s['label']) for s in sources}
    n = len(data['lengths'])
    if not n or set(data['splits']) != {'train'}:
        raise ValueError('train windows required')
    fields = ('track_ids', 'groups', 'splits', 'views', 'frame_ids', 'source_sha256')
    if any(len(data[k]) != n for k in fields + ('labels', 'mask')):
        raise ValueError('inconsistent window metadata')
    if [len(x) for x in data['frame_ids']] != data['lengths'].tolist():
        raise ValueError('missing original frame identities')
    keys = list(zip(data['source_sha256'], data['groups'], data['views'], data['labels'].tolist()))
    keep = torch.tensor([key in allowed for key in keys])
    if not keep.any():
        raise ValueError('no retained prediction windows')
    obs = torch.repeat_interleave(keep, data['lengths'])
    result = {k: data[k] for k in ('window', 'feature_dim', 'feature_profile')}
    result.update({k: data[k][obs] for k in ('features', 'frame_y')})
    result.update({k: data[k][keep] for k in ('labels', 'lengths', 'mask')})
    for k in fields:
        result[k] = [v for v, use in zip(data[k], keep.tolist()) if use]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'sources', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    sources = json.loads(args.sources.read_text(encoding='utf-8'))
    history = protection(ROOT / 'outputs/joint', sources)
    if history['excluded'] or history['missing']:
        raise ValueError('overlap or incomplete evaluation records')
    data = torch.load(args.cache, weights_only=True, map_location='cpu')
    clean = select_windows(data, sources)
    frames = {(s, i) for s, seq in zip(clean['source_sha256'], clean['frame_ids']) for i in seq}
    report = dict(cache_sha256=sha(args.cache), sources_sha256=sha(args.sources),
                  unique_source_frames=len(frames), windows=len(clean['labels']),
                  positive=int(clean['labels'].sum()), excluded=len(data['labels'])-len(clean['labels']))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(clean, args.out)
    args.out.with_suffix('.json').write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == '__main__':
    main()
