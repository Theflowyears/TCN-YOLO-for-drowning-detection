"""Convert a screened snapshot into review work or a reviewed single-class YOLO supplement."""
from collections import Counter, defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
import shutil
import sys

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from drone_rescue.data.lineage import TASKS, audit

QUARANTINE=ROOT/'data/external/rescue_v2_candidates'


def swimmer_boxes(text):
    boxes=[]
    for line in text.splitlines():
        if not line.strip():
            continue
        label,*coords=line.split()
        if label not in ('0','1','2','3','4') or len(coords)!=4:
            raise ValueError('unknown source class or box format')
        x,y,w,h=map(float,coords)
        if not all(0<=v<=1 for v in (x,y,w,h)) or min(w,h)<=0:
            raise ValueError('invalid normalized box')
        if label=='0':
            boxes.append([x,y,w,h])
    return boxes


def snapshot(screen):
    if len(screen['screened'])!=screen['new']:
        raise ValueError('incomplete screening snapshot')
    warnings=defaultdict(list)
    for pair in screen['pending_review']:
        for left,right in [('path','match'),('match','path')]:
            warnings[pair[left]].append([pair[right],pair['distance']])
    if any('seadronessee' in Path(x).parts for x in screen['screened']):
        names=yaml.safe_load((QUARANTINE/'seadronessee/data.yaml').read_text())['names']
        if names[0]!='swimmer':
            raise ValueError('source class mapping changed')
    for file,digest in screen['screened'].items():
        path=Path(file).resolve()
        source=path.relative_to(QUARANTINE.resolve()).parts[0]
        meta=json.loads(path.with_name(path.name+'.json').read_text('utf8'))
        if meta['sha256']!=digest or sha256(path.read_bytes()).hexdigest()!=digest or meta['file']!=path.name:
            raise ValueError(f'stale metadata {file}')
        boxes=swimmer_boxes(meta['annotations']) if source=='seadronessee' else []
        yield dict(path=str(path),source=source,source_sha256=digest,license=meta['license'],
                   source_url=meta.get('url',meta.get('sources')),member=meta.get('member'),
                   matches=warnings[file],boxes=boxes,verified_empty=False,reviewed=False,
                   license_ok=False,distinct_original=False,group='',session_id='')


def eligible(item,decision):
    if decision.get('reviewed') is not True:
        return None
    if (decision.get('license_ok') is not True or decision.get('distinct_original') is not True
            or not (decision.get('group') or '').strip() or not (decision.get('session_id') or '').strip()):
        raise ValueError('review incomplete: rights, distinct original and recording group required')
    boxes=decision['boxes']
    if bool(boxes)==(decision.get('verified_empty') is True):
        raise ValueError('supply person boxes or explicitly verify no person')
    if item['source_sha256']!=decision['source_sha256'] or item['license']!=decision['license']:
        raise ValueError('decision is for another file or license')
    lines=[]
    for x,y,w,h in boxes:
        if not (0<w<=1 and 0<h<=1 and w/2-1e-5<=x<=1-w/2+1e-5 and h/2-1e-5<=y<=1-h/2+1e-5):
            raise ValueError('out-of-bounds person box')
        lines.append(f'0 {x} {y} {w} {h}\n')
    if len(lines)!=len(set(lines)):
        raise ValueError('duplicate label')
    return dict(source_sha256=item['source_sha256'],source=item['source'],frame=0,split='train',task='detector',
                group=decision['group'],session_id=decision['session_id'],license=item['license'],license_ok=True,
                valid=True,reviewed=True,annotated=bool(boxes),verified_empty=not boxes),''.join(lines)


def read_lines(path):
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--screen',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--decisions',type=Path)
    p.add_argument('--registry',type=Path,help='existing frame register including all protected partitions')
    args=p.parse_args()
    items=list(snapshot(json.loads(args.screen.read_text())))
    if not args.decisions:
        args.out.mkdir(parents=True,exist_ok=False)
        with (args.out/'review.jsonl').open('w',encoding='utf8') as f:
            for item in items:
                print(json.dumps(item),file=f)
        summary=dict(files=len(items),with_swimmer_boxes=sum(bool(i['boxes']) for i in items),
                     boxes=sum(len(i['boxes']) for i in items),with_matches=sum(bool(i['matches']) for i in items),
                     sources=dict(Counter(i['source'] for i in items)),approved=0)
        (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
        print(summary)
        return
    if not args.registry:
        p.error('protected registry required for admission')
    known={i['path']:i for i in items}
    selected={}
    for decision in read_lines(args.decisions):
        item=known[decision['path']]
        result=eligible(item,decision)
        if result:
            row,labels=result
            if row['source_sha256'] in selected:
                raise ValueError('duplicate accepted image')
            selected[row['source_sha256']]=(row,item['path'],labels)
    prior=list(read_lines(args.registry))
    if not selected or not {'val','test'}<={r['split'] for r in prior}:
        p.error('need accepted images and protected validation and test sources')
    if any(r['source_sha256'].lower() in selected for r in prior):
        raise ValueError('already registered image')
    audit(prior+[t[0] for t in selected.values()],{k:1 for k in TASKS})
    args.out.mkdir(parents=True,exist_ok=False)
    for folder in ('images','labels'):
        (args.out/folder).mkdir()
    with (args.out/'train.txt').open('w') as train,(args.out/'frames.jsonl').open('w') as frames:
        for digest,(row,path,labels) in selected.items():
            dst=args.out/'images'/(digest+'.jpg')
            shutil.copyfile(path,dst)
            (args.out/'labels'/(digest+'.txt')).write_text(labels)
            print(dst.resolve().as_posix(),file=train)
            print(json.dumps(row),file=frames)


if __name__=='__main__':
    main()
