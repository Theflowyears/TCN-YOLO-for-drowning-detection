"""Negative controls for the UDDD index probe. Never use these weights for deployment."""
import statistics
import time
import torch
from v3_underwater_probe import OUT, O, read, sha, split, metrics, _train_motion_net, WaterMotionStdKinTCN
from v3_sources import dump

DEST = OUT / 'controls'
CONFIG = O.parent / 'dual_v2/surface.json'


def inputs(raw, mode):
    x = raw.clone()
    if mode == 'dynamic':
        x[:, :, :8] = 0
    elif mode == 'clock':
        x.zero_()
        x[:, :, [22, 23, 31]] = raw[:, :, [22, 23, 31]]
    else:
        raise ValueError(mode)
    return x


def run():
    torch.set_num_threads(2)
    path = OUT / 'index.pt'
    key = dict(index=sha(path), config=sha(CONFIG), code=sha(__file__),
               probe=sha('scripts/v3_underwater_probe.py'), trainer=sha('scripts/train_paired_motion.py'),
               model=sha('src/drone_rescue/temporal/tcn.py'))
    if key['index'] != read(OUT / 'inventory.json')['index_sha256']:
        raise ValueError('changed index')
    rows = torch.load(path, weights_only=True)['windows']
    raw = torch.stack([r['x'] for r in rows])
    m = torch.stack([r['mask'] for r in rows])
    labels = torch.tensor([r['labels'] for r in rows])
    labels[labels == 1] = -100
    labels[labels == 2] = 1
    y = labels[:, -1]
    cfg = read(CONFIG)
    DEST.mkdir(exist_ok=True)
    trials = []
    for seed in (42, 123, 2026):
        parent = read(OUT / str(seed) / 'report.json')
        if (parent['index_sha256'], parent['code'], parent['training_code']) != (key['index'], key['probe'], key['trainer']):
            raise ValueError('stale parent')
        baseline = parent['conditions']['scratch']
        for mode in ('clock', 'dynamic'):
            x = inputs(raw, mode)
            pred = []
            folds = []
            for i in range(5):
                tr, va = split(rows, i)
                ref = OUT / str(seed) / f'scratch_{i}.pt'
                if sha(ref) != baseline['folds'][i]['sha256']:
                    raise ValueError('changed control')
                original = torch.load(ref, weights_only=True)
                if original['train'] != tr or original['validation'] != va:
                    raise ValueError('changed folds')
                dest = DEST / f'{mode}_{seed}_{i}.pt'
                net = WaterMotionStdKinTCN(hidden_dim=24, layers=2, dilations=(1,2))
                identity = dict(key=key, seed=seed, mode=mode, fold=i, parent=sha(ref), diagnostic_only=True)
                if not dest.exists():
                    start = time.monotonic()
                    net, losses, _ = _train_motion_net(
                        x[tr], m[tr], labels[tr], y[tr], torch.full((len(tr),),16), ['UDDD']*len(tr),
                        None, model_type=WaterMotionStdKinTCN, epochs=cfg['epochs'], lr=cfg['learning_rate'],
                        label_smoothing=cfg['label_smoothing'], seed=seed, device='cpu',
                        weight_decay=cfg['weight_decay'], dropout=cfg['dropout'], pos_weight=cfg['pos_weight'],
                        hidden_dim=24, layers=2, no_perturb=True, endpoint=True)
                    for head in (net.head, net.frame_head):
                        if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in head.parameters()):
                            raise ValueError('missing gradient')
                    torch.save(dict(identity=identity, parameters=net.state_dict(), seconds=time.monotonic()-start,
                                    loss=losses[-1]), dest.with_suffix('.tmp'))
                    dest.with_suffix('.tmp').rename(dest)
                saved = torch.load(dest, weights_only=True)
                if saved['identity'] != identity:
                    raise ValueError('control mismatch')
                net.load_state_dict(saved['parameters'])
                net.eval()
                with torch.no_grad():
                    w, f = net(x[va], m[va])
                    # Missing slots cannot affect either head, including through cumulative motion.
                    changed = x[va].masked_fill(~m[va].unsqueeze(-1), 37.)
                    for a,b in zip((w,f),net(changed,m[va]),strict=True):
                        torch.testing.assert_close(a,b,atol=1e-6,rtol=0)
                    p = w.softmax(-1)[:,1]
                    q = f[:,-1].softmax(-1)[:,1]
                    if not torch.isfinite(p+q).all():
                        raise ValueError('nonfinite risk')
                    pred.extend(zip(va,p.tolist(),q.tolist()))
                    folds.append(dict(fold=i,sha256=sha(dest),seconds=saved['seconds'],loss=saved['loss'],**metrics(y[va],p)))
            pred.sort()
            ids = [r[0] for r in pred]
            if ids != [r[0] for r in baseline['predictions']]:
                raise ValueError('changed evaluation windows')
            result = metrics(y[ids],torch.tensor([r[1] for r in pred]))
            print(seed, mode, result, flush=True)
            trials.append(dict(seed=seed, mode=mode, folds=folds, predictions=pred, window=result,
                               endpoint=metrics(y[ids],torch.tensor([r[2] for r in pred]))))
    means = {mode:{k:statistics.mean(t['window'][k] for t in trials if t['mode']==mode)
                   for k in ('ba','auc')} for mode in ('clock','dynamic')}
    dump(DEST/'report.json',dict(diagnostic_only=True, key=key, trials=trials, means=means, approved_frames=0,
         blind=0, limitation='Single underwater corpus. Unknown identity, session and timing.'))
    print(means)


if __name__ == '__main__':
    run()
