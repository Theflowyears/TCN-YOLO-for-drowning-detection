"""Audit Roboflow v6 exported image families against the frozen YOLO manifest."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from run_v3 import ROOT, O, sha


def family(name):
    match = re.fullmatch(r'(.+)\.rf\.[a-f0-9]{32}\.jpg',name)
    if not match:
        raise ValueError(name)
    return match[1].casefold()


def validation(path, prior, rows):
    hashes = {sha(Path(s)) for s in path.read_text(encoding='utf-8-sig').splitlines() if s}
    trained = {r['family'] for r in rows if r['seen']}
    return dict(manifest=sha(path), unique=len(hashes), training_overlap=len(hashes & prior),
                export_overlap=sum(r['sha256'] in hashes for r in rows),
                family_hits=sum(r['sha256'] in hashes and r['family'] in trained for r in rows))


def audit(base, manifest):
    prior = {sha(Path(s)) for s in manifest.read_text(encoding='utf-8-sig').splitlines() if s}
    groups = defaultdict(set)
    digests = defaultdict(set)
    rows = []
    for split in ('train','valid','test'):
        for p in sorted((base/split/'images').glob('*.jpg')):
            key = family(p.name)
            h = sha(p)
            groups[key].add(split)
            digests[h].add(split)
            label = base/split/'labels'/p.with_suffix('.txt').name
            labels = Counter()
            if label.exists():
                for line in label.read_text().splitlines():
                    if not line.strip():
                        continue
                    c,*box = line.split()
                    if c not in ('0','1','2') or len(box)!=4 or not all(0<=float(x)<=1 for x in box):
                        raise ValueError(label)
                    labels[c]+=1
            rows.append(dict(split=split, family=key, sha256=h, name=p.name, seen=h in prior,
                             label_sha=sha(label) if label.exists() else None, classes=dict(labels)))
    counts = Counter(r['family'] for r in rows if r['split']=='train')
    directory = manifest.parent.parent/'joint_1216/detection_v8'
    checks = {name:validation(directory/(name+'_val.txt'),prior,rows) for name in ('surface','aerial')}
    return dict(rows=rows, manifest=sha(manifest), code=sha(Path(__file__)), validation=checks,
                seen_by_split=dict(Counter(r['split'] for r in rows if r['seen'])),
                prior_unique=len(prior), unique=len(digests), families=len(groups),
                train_family_counts=dict(Counter(counts.values())),
                repeated_families=sum(len(v)>1 for v in groups.values()),
                repeated_sha=sum(len(v)>1 for v in digests.values()),
                seen=sum(r['seen'] for r in rows), missing_labels=sum(r['label_sha'] is None for r in rows),
                split_counts=dict(Counter(r['split'] for r in rows)),
                readme=sha(base/'README.roboflow.txt'), config=sha(base/'data.yaml'),
                status='quarantine', eligible=0)


if __name__ == '__main__':
    result = audit(ROOT.parent/'drone-rescue-detection/data/external/ai_drone_lifeguard',
                   O.parent/'dual_v2/unique_train.txt')
    if result['split_counts']!={'train':981,'valid':164,'test':164} or result['prior_unique']!=7807:
        raise ValueError('unexpected export or training manifest')
    (O/'reports/ai_drone_v6.json').write_text(json.dumps(result,sort_keys=True),encoding='utf8')
    print({k:v for k,v in result.items() if k!='rows'})
