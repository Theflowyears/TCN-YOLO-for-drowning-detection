"""Inspect the publisher export. Never infer manual keyframes or track IDs from dense boxes."""
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile
import json
from run_v3 import O, sha

REV = 'b75850a26cc8e6b255bd09ffb26c333adce4fa2a'
DIGEST = '09d83ee81e11417ca5051f13c352d51ae0ea91b065cfd96814c15c2c2c5eb8bb'
BASE = O/'acquisition/lifeguard'


def inspect_clip(xml):
    root = ElementTree.fromstring(xml)
    frames = root.findall('image')
    if not frames or root.findall('track'):
        raise ValueError('unexpected CVAT export')
    counts = Counter()
    previous = False
    for index, frame in enumerate(frames):
        if int(frame.attrib['id']) != index:
            raise ValueError('missing or unordered frame')
        boxes = frame.findall('box')
        for box in boxes:
            label = box.attrib['label']
            if label not in ('swim', 'drown'):
                raise ValueError('unknown behavior')
            counts[label] += 1
            counts['key_flags'] += int('keyframe' in box.attrib)
            counts['id_flags'] += int('track_id' in box.attrib)
            counts['manual_flags'] += int(box.get('source') == 'manual')
            x,y,r,b = (float(box.attrib[k]) for k in ('xtl','ytl','xbr','ybr'))
            counts['invalid'] += int(not (0 <= x < r <= int(frame.get('width')) and
                                          0 <= y < b <= int(frame.get('height'))))
        labels = [b.get('label') for b in boxes]
        present = 'drown' in labels
        counts['multi'] += int(len(boxes)>1)
        counts['both'] += int(present and 'swim' in labels)
        counts['multiple_drown'] += int(labels.count('drown')>1)
        counts['drown_frames'] += int(present)
        counts['presence_runs'] += int(present and not previous)
        previous = present
    return dict(counts,frames=len(frames))


def split_overlap(train, test):
    if train & test:
        raise ValueError('duplicate clip across partitions')
    return sorted({s[:11] for s in train} & {s[:11] for s in test})


def audit(path):
    if sha(path) != DIGEST:
        raise ValueError('unexpected publisher archive')
    prefix = f'drowning-detection-{REV}/'
    with ZipFile(path) as z:
        if z.testzip():
            raise ValueError('archive CRC')
        def partition(name):
            return {s.split(',')[0] for s in z.read(prefix+'dataset_utils/splitlists/'+name+'.csv').decode().splitlines()}
        rows = {Path(p).stem:inspect_clip(z.read(p)) for p in z.namelist()
                if p.startswith(prefix+'dataset_lifeguard/labels/') and p.endswith('.xml')}
        catalog = z.read(prefix+'dataset_lifeguard/datalist.csv').decode().splitlines()
        overlap = {}
        for key in ['']+[f'{i}_' for i in range(1,10)]:
            a,b = partition(key+'train'),partition(key+'test')
            overlap[key or 'default'] = split_overlap(a,b)
            if a|b != rows.keys():
                raise ValueError('split coverage '+key)
    total = Counter()
    for row in rows.values():
        total.update(row)
    return dict(url='https://codeload.github.com/Z5cc/drowning-detection/zip/'+REV,
                sha256=DIGEST, bytes=path.stat().st_size, code=sha(Path(__file__)),
                status='metadata_only', rights='annotation and third-party footage rights unresolved',
                catalog=len(catalog), clips=len(rows), sources=len({k[:11] for k in rows}),
                positive_clips=sum(r['drown_frames']>0 for r in rows.values()),
                overlap=overlap, totals=dict(total), supervised_frames=0, blind_events=0, rows=rows)


if __name__ == '__main__':
    report = audit(BASE/'source.zip')
    (BASE/'audit.json').write_text(json.dumps(report,indent=2,sort_keys=True),encoding='utf8')
    print({k:v for k,v in report.items() if k!='rows'})
