"""Audit geometry-only sample coverage against all screened TCN folds."""
from collections import Counter
import torch
from v3_dense_review import DEST, R, rows, read, sha, dump

O=R.parent


def observations(records):
    seen=set()
    for r in records:
        if r['reason']!='geometry_only':
            continue
        for f,valid in zip(r['frame_ids'],r['mask'],strict=True):
            if valid:
                seen.add((r['source'],f))
    return seen


def main():
    index=DEST/'windows.json'
    windows=read(index)
    if not windows['complete'] or sha(DEST/'report.json')!=windows['inputs']:
        raise ValueError('unfinished dense audit')
    eligible=observations(windows['rows'])
    if len(eligible)!=windows['geometry_unique_frames']:
        raise ValueError('wrong unique count')
    tracks={t['id']:t for t in rows('tracks')}
    all_candidates={(tracks[r['track']]['source_sha256'],r['frame']) for r in rows('frames')}
    if not eligible<=all_candidates:
        raise ValueError('frames not registered')
    summary=O/'pretraining/E23g/summary.json'
    sources={h for h,_ in eligible}
    folds=[]
    seen=set()
    combined=set()
    for trial in read(summary)['trials']:
        for i,fold in enumerate(trial['folds']):
            for arm in ('E23f','E23g'):
                seed=trial['seed']
                key=(seed,i,arm)
                path=O/'pretraining'/arm/str(seed)/f'fold{i}.pt'
                if key in seen or sha(path)!=fold[arm]['input_sha256'] or sha(path.with_suffix('.pth'))!=fold[arm]['checksum']:
                    raise ValueError('invalid SSL fold')
                seen.add(key)
                data=torch.load(path,weights_only=True)
                training=set()
                validation=set()
                for h,g,frames in zip(data['sources'],data['clips'],data['frames'],strict=True):
                    target=validation if g in data['validation_groups'] else training
                    target.update((h,f) for f in frames)
                if (training & validation or len(training)!=fold[arm]['train_frames'] or
                    len(validation)!=fold[arm]['validation_frames']):
                    raise ValueError('invalid frame coverage')
                combined.update(training|validation)
                folds.append(dict(seed=seed,arm=arm,fold=i,ssl_train_overlap=len(eligible&training),
                                  ssl_validation_overlap=len(eligible&validation),
                                  common_train_sources=len(sources&{h for h,_ in training})))
    if seen!={(seed,i,a) for seed in (42,123,2026) for i in range(5) for a in ('E23f','E23g')}:
        raise ValueError('missing folds')
    report=dict(diagnostic_only=True,approved_frames=0,blind=0,code=sha(__file__),index=sha(index),summary=sha(summary),
                geometry_frames=len(eligible),geometry_sources=len(sources),ssl_unique_frames=len(combined),
                common_sources=len(sources&{h for h,_ in combined}),geometry_overlap=len(eligible&combined),
                registry_overlap=len(all_candidates&combined),checks=len(folds),folds=folds,
                limitation='Frame identity only. Shared recordings cannot be independent test material.')
    dump(DEST/'lineage.json',report)
    print({k:v for k,v in report.items() if k!='folds'})
    if report['registry_overlap']:
        raise ValueError('SSL overlaps original candidate frames')


if __name__=='__main__':
    main()
