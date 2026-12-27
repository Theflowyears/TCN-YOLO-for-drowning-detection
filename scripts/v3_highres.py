"""Opt-in single-process 960px diagnostic. Keep the frozen 640 runner unchanged."""
from pathlib import Path
from unittest.mock import patch
import dual_infer
from v3_infer import contract, digest, plain, write, sha
import gc
import json
import torch

Scorer = dual_infer.JointScorer


def large(*args, imgsz, **kwargs):
    if imgsz != 640:
        raise ValueError('unexpected detector baseline')
    return Scorer(*args, imgsz=960, **kwargs)


def provenance():
    files = [Path(__file__), Path('scripts/dual_infer.py'), Path('scripts/v3_infer.py'),
             *sorted(Path('src/drone_rescue').rglob('*.py'))]
    return {str(p.resolve().relative_to(Path.cwd()).as_posix()): sha(p) for p in files}


def validate(streams):
    sizes = {s.get('detector_size', 640) for s in streams.values()}
    if sizes == {640} and all('scripts/v3_highres.py' not in s['code'] for s in streams.values()):
        return 640
    if sizes != {960} or any(s['code'] != provenance() for s in streams.values()):
        raise ValueError('mixed resolutions or changed high-resolution inference code')
    return 960


def infer(cfg, items, folder, branches, device):
    legacy = contract(cfg)
    code = provenance()
    result = {}
    for branch in branches:
        for row in items:
            if sha(row['video']) != row['video_sha256']:
                raise ValueError('changed input')
        # CLI only. The frozen extractor constructs one independent scorer per call.
        with patch.object(dual_infer, 'JointScorer', large):
            raw = dual_infer.extract(legacy, branch, items, device, stage=cfg['tracking'])
        data = json.loads(json.dumps(raw, default=plain, allow_nan=False))
        features = cfg['features'] if branch == 'motion' else 'motion32_mask_v3'
        key = digest([cfg[branch], cfg['tracking'], features, items, device, code])
        data.update(key=key, code=code, weights=digest(cfg[branch]), device=device,
                    checksum=digest(data['rows']), detector_size=960)
        write(folder / (branch + '.json'), data)
        result[branch] = data
        gc.collect()
        torch.cuda.empty_cache()
    return result
