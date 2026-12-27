"""Count only training media and quarantine duplicate exports. Never deserialize downloaded weights."""
from v3_kaggle import OUT
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,zipfile
import yaml


def origin(name):
    return Path(name).stem.casefold().split('.rf.',1)[0]


def audit(p,prior):
    meta=json.loads(p.with_suffix('.json').read_text())
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=meta['sha256']:raise ValueError('archive changed')
    groups=defaultdict(list)
    counts=Counter()
    with zipfile.ZipFile(p) as z:
        coco={}
        files=set(z.namelist())
        configs=[yaml.safe_load(z.read(n)) for n in files if n.endswith('data.yaml')]
        names=configs[0]['names'] if configs else []
        conflicts={}
        if meta['ref']=='usman34/hydrovigilance-uav-flood-vision-dataset':
            page=('drowning_victim','waving_for_help','swimmer_normal','responder_rescuer')
            conflicts={i:dict(page=name,archive=names[i]) for i,name in enumerate(page) if name!=names[i]}
        digests=set()
        for n in z.namelist():
            if n.endswith('_annotations.coco.json') and 'train' in Path(n).parts:
                coco=json.loads(z.read(n))
        classes={c['id']:c['name'] for c in coco.get('categories',[])}
        images={r['id']:r for r in coco.get('images',[])}
        for a in coco.get('annotations',[]):
            row=images[a['image_id']]
            x,y,w,h=map(float,a['bbox'])
            if not (w>0 and h>0 and x>=0 and y>=0 and x+w<=row['width']+1 and y+h<=row['height']+1):
                counts['invalid_box']+=1
                continue
            counts[classes[a['category_id']]]+=1
        for n in z.namelist():
            path=Path(n)
            if path.suffix.lower() not in ('.jpg','.jpeg','.png'):continue
            if any(a.lower() in ('val','valid','test','validation') for a in path.parts):
                counts['held_out_skipped']+=1
                continue
            if 'train' not in path.parts:
                counts['unknown_split']+=1
                continue
            digests.add(hashlib.sha256(z.read(n)).hexdigest())
            if names:
                label=n.replace('images/','labels/').rsplit('.',1)[0]+'.txt'
                if label not in files:
                    counts['missing_label']+=1
                    continue
                for line in z.read(label).decode('utf-8-sig').splitlines():
                    if not line.strip():continue
                    fields=line.split()
                    if len(fields)!=5:
                        counts['unsupported_format']+=1
                        continue
                    cls=int(fields[0])
                    x,y,w,h=map(float,fields[1:])
                    if not (0<=cls<len(names) and 0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1):
                        counts['invalid_box']+=1
                        continue
                    counts[f'unresolved_id_{cls}' if cls in conflicts else names[cls]]+=1
            groups[origin(n)].append(n)
    overlap=len(prior & digests)
    prior.update(digests)
    result=dict(ref=meta['ref'],license_hint=meta['license_hint'],embedded_licenses=coco.get('licenses'),
                exact_previous=overlap,class_conflicts=conflicts,
                training_images=sum(map(len,groups.values())),name_groups=len(groups),unique_bytes=len(digests),
                repeated_names=sum(len(g)-1 for g in groups.values()),counts=dict(counts),
                note='Filename grouping is only a proxy. Unresolved original recording, event boundaries or usage rights.',
                supervised=0,blind=0)
    p.with_suffix('.groups.json').write_text(json.dumps(groups,sort_keys=True))
    p.with_suffix('.audit.json').write_text(json.dumps(result,indent=2))
    print(result)
    return result


def main():
    from v3_sources import digest
    old=OUT.parents[2]/'dual_v2/unique_train.txt'
    prior={digest(Path(n)) for n in old.read_text(encoding='utf-8-sig').splitlines()}
    prior.update(json.loads(line)['sha256'] for line in (OUT.parent/'sea/screened.jsonl').read_text().splitlines())
    reports=[]
    for p in sorted(OUT.glob('*/*.zip')):
        if p.with_suffix('.json').exists() and not p.parent.name.startswith('bhushankumarkashyap_'):
            reports.append(audit(p,prior))
    (OUT/'report.json').write_text(json.dumps(reports,indent=2))


if __name__=='__main__':
    main()
