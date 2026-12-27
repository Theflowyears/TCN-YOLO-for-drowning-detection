"""Recount research inputs and verify the frozen replay chain without granting data approval."""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.historical_holdouts import protection, sha
from scripts.filter_motion_windows import select_windows


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def lines(path):
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def check(condition, detail):
    if not condition:
        raise ValueError(f'inconsistent experiment: {detail}')


def tensor_file(path):
    return torch.load(path, weights_only=True, map_location='cpu')


def verify(run):
    clean = run / 'filtered16'
    sources = read(clean / 'sources.json')
    history = protection(ROOT / 'outputs/joint', sources)
    check(not history['missing'] and not history['excluded'], 'historical holdouts')
    videos = {r['sha256']: Path(r['path']) for r in sources}
    for key, path in videos.items():
        check(sha(path) == key, path)
    detector = list(lines(run / 'index/sources.jsonl'))
    originals = {r['sha256'] for r in detector}
    check(len(originals) == len(detector) == read(run / 'index/audit.json')['distinct_files'], 'image list')
    check(not any('DJI_0804' in r['path'] for r in detector), 'publisher test day')
    for model in ('balanced', 'balanced_s'):
        for file, digest in read(run / model / 'provenance.json').items():
            check(sha(ROOT / file) == digest, file)
    pack = tensor_file(clean / 'features.pt')
    frames = set()
    non_proxy = set()
    for r in lines(clean / 'frames.jsonl'):
        source = sources[r['track']]
        check(source['sha256'] == r['source_sha256'] and source['role'] == r['role'], 'trajectory')
        key = (r['source_sha256'], r['frame'])
        frames.add(key)
        if r['role'] != 'proxy_float':
            non_proxy.add(key)
    window_frames = {(key, frame) for key, seq in zip(pack['source_sha256'], pack['frame_ids'], strict=True)
                     for frame in seq}
    check(frames == window_frames and len(frames) == read(clean / 'summary.json')['unique_source_frames'],
          'supervised frame identities')
    cache = run / 'aligned_n.pt'
    check(sha(cache) == read(clean / 'aligned.json')['cache_sha256'], cache)
    expected = select_windows(tensor_file(cache), sources)
    aligned = tensor_file(clean / 'aligned.pt')
    for k, value in expected.items():
        check(torch.equal(value, aligned[k]) if torch.is_tensor(value) else value == aligned[k], k)
    training = set()
    validation = set()
    ssl = clean / 'selfsup'
    windows = list(lines(ssl / 'windows.jsonl'))
    for r in windows:
        check(r['sha256'] not in videos and r['sha256'] not in history['blocked']['hash'], r['clip'])
        check(r['split'] in ('train', 'val'), 'self-supervised split')
        dest = training if r['split'] == 'train' else validation
        dest.update((r['sha256'], n) for n in r['frames'])
    check(not training.intersection(validation), 'overlapping reconstruction frames')
    check(len(training) == read(ssl / 'summary.json')['distinct_train_frames'], 'reconstruction count')
    check(sha(ssl / 'windows.jsonl') == sha(run / 'selfsup/windows.jsonl'), 'window mapping')
    encoder = tensor_file(run / 'encoder.pth')
    check(sha(ssl / 'pretrain.pt') == encoder['data_sha256'], 'encoder training data')
    check(len(windows) == encoder['train_windows'] + encoder['validation_windows'], 'encoder windows')
    config = read(run / 'aligned.json')
    for k in ('temporal', 'aerial_temporal', 'review_weights', 'pose_weights', 'detector'):
        path = ROOT / config[k]['path']
        check(sha(path) == config[k]['sha256'], k)
        if k in ('temporal', 'aerial_temporal'):
            model = tensor_file(path)
            features = clean / ('aligned.pt' if k == 'temporal' else 'features.pt')
            check(model['features_sha256'] == sha(features) and
                  model['initial_sha256'] == sha(run / 'encoder.pth'), k + ' inputs')
    check(config['detector']['sha256'] == read(cache.with_suffix('.json'))['detector'], 'tracking detector')
    report = read(run / 'aligned_replay.json')
    check(report['config_sha256'] == sha(run / 'aligned.json'), 'replay config')
    check(report['manifest_sha256'] == config['manifest_sha256'] ==
          sha(ROOT / 'outputs/joint/maritime-waterborne-rescue-diagnostic.json'), 'replay manifest')
    return dict(diagnostic_only=True, detector_index_unique=len(originals),
                supervised_unique=len(frames), supervised_excluding_proxy_only=len(non_proxy),
                self_supervised_train_unique=len(training), self_supervised_val_unique=len(validation),
                aligned_windows=len(aligned['lengths']), replay_config_sha256=report['config_sha256'],
                historical_manifests=len(history['manifests']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.run)
    args.out.write_text(json.dumps(result, indent=2))
    print(result)
