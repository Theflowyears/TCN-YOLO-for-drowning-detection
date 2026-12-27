"""Trace staged detection images back through the V8 builder without approving labels."""
from collections import Counter,defaultdict
from pathlib import Path
import json,hashlib,csv
from concurrent.futures import ThreadPoolExecutor

O=Path('outputs/experiments/dual_v3')
V=O.with_name('dual_v2')
EX=O.parent
D=Path('../drone-rescue-detection/data')
J=Path('outputs/joint')
POOLS={'td2_dst_all':[D/'raw/traindata2/images',D/'raw/drowing(DST1005)'],
       'skpalu':[D/'external/skpalu'],'buoys_neg':[Path('data/external/rescue_v2_candidates/buoys')],
       **{name:[J/folder/'images'] for name,folder in {
          'small_zoom':'yolo_small_positive_zoom','synbase_wx':'synbase_weather_mix',
          'swiftwater_w8':'yolo_swiftwater_wave8','openwater_w7':'yolo_openwater_wave7',
          'maritime_small':'maritime_small_targets','surf_aer_rev':'yolo_surface_aerial_reviewed'}.items()}}
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    auto={r['source_sha256']:r for r in map(json.loads,(EX/'joint_1216/auto_images/frames.jsonl').read_text().splitlines())}
    paths=defaultdict(list)
    for k,dirs in POOLS.items():
        for folder in dirs:
            for p in sorted(folder.rglob('*')):
                if p.suffix.lower() in ('.jpg','.jpeg','.png'):
                    paths[k,p.name].append(p)
    for r in map(json.loads,(EX/'joint_1214/review/review.jsonl').read_text(encoding='utf-8-sig').splitlines()):
        paths['auto_images',r['source_sha256']].append(Path(r['path']))
    def inspect(p):
        key=p.parent.parent.name
        h=sha(p)
        meta=auto.get(p.stem,{}) if key=='auto_images' else {}
        refs=paths[key,p.stem if key=='auto_images' else p.name.removeprefix(key+'_')]
        originals=[q for q in refs if q.is_file() and sha(q)==h]
        parts={part.lower() for q in originals for part in q.parts}
        flags=[]
        if key in ('small_zoom','maritime_small','surf_aer_rev'):flags.append('derived_or_crop')
        if key=='synbase_wx':flags.append('synthetic')
        if key in ('buoys_neg','auto_images','td2_dst_all'):flags.append('automatic_or_enriched_labels')
        if parts & {'test','val','validation','valid'}:flags.append('publisher_holdout_path')
        if not originals:flags.append('unresolved')
        if len(originals)>1:flags.append('multiple_paths')
        lb=p.parent.parent/'labels'/p.with_suffix('.txt').name
        classes=Counter()
        for line in lb.read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                c,*box=line.split()
                if len(box)!=4:raise ValueError(str(lb))
                classes[c]+=1
        return dict(path=str(p),pool=key,image_sha256=h,upstream=[q.as_posix() for q in originals],
                    label_sha256=sha(lb),staged_format='YOLO xywh normalized',classes=dict(classes),
                    source=meta.get('source',key),license_hint=meta.get('license'),flags=flags,
                    status='pending_review',approved=False)
    staged=list(map(Path,(V/'unlinked_staged.txt').read_text(encoding='utf8').splitlines()))
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(inspect,staged))
    result=dict(rows=len(rows),unique=len({r['image_sha256'] for r in rows}),linked=sum(bool(r['upstream']) for r in rows),
                pools=dict(Counter(r['pool'] for r in rows)),flags=dict(Counter(f for r in rows for f in r['flags'])),
                classes=dict(Counter(k for r in rows for k in r['classes'])),approved=0)
    out=O/'reports'
    (out/'detector_lineage.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (out/'detector_audit.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':main()
