"""Compare full-frame BGR digests after seeking against decoding from frame zero."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2

ROOT=Path('outputs/experiments/dual_v3')
REG=ROOT/'registry'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def sequential(cap,indices):
    if not indices or min(indices)<0 or cap.get(cv2.CAP_PROP_POS_FRAMES)!=0:
        raise ValueError('need nonnegative slots and a fresh decoder')
    for i in range(max(indices)+1):
        if not cap.grab():
            raise ValueError(f'short decode at {i}')
        if i in indices:
            ok,image=cap.retrieve()
            if not ok or image is None:
                raise ValueError(f'missing pixels at {i}')
            yield i,image


def fingerprint(cap,image):
    return dict(sha256=hashlib.sha256(image).hexdigest(),shape=list(image.shape),
                pts_ms=cap.get(cv2.CAP_PROP_POS_MSEC))


def inspect(path,slots,probes):
    frames={}
    print('MODE continuous',file=sys.stderr,flush=True)
    cap=cv2.VideoCapture(str(path))
    try:
        for i,image in sequential(cap,slots):
            frames[i]=fingerprint(cap,image)
    finally:
        cap.release()
    for i in sorted(probes):
        print('MODE seek',i,file=sys.stderr,flush=True)
        cap=cv2.VideoCapture(str(path))
        try:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES,i):
                frames[i]['seek_error']='seek'
                continue
            ok,image=cap.read()
            if not ok:
                frames[i]['seek_error']='decode'
                continue
            frames[i]['seek']=fingerprint(cap,image)
        finally:
            cap.release()
    return frames


def differences(frames):
    return [int(i) for i,r in frames.items() if 'seek_error' in r or
            ('seek' in r and any(r[k]!=r['seek'][k] for k in ('sha256','shape','pts_ms')))]


def inputs():
    def load(name):
        return list(map(json.loads,(REG/(name+'.jsonl')).read_text(encoding='utf8').splitlines()))
    tracks=defaultdict(list)
    for r in load('frames'):
        tracks[r['track']].append(r['frame'])
    sources=defaultdict(list)
    for t in load('tracks'):
        sources[t['source_sha256']].append(sorted(tracks[t['id']]))
    for s in load('sources'):
        h=s['sha']
        if h in sources:
            ids={i for track in sources[h] for i in track}
            probes={track[0] for track in sources[h]} | {max(ids)}
            yield Path(s['path']),h,ids,probes


def audit():
    out=ROOT/'reports/pair_pixels'
    out.mkdir(exist_ok=True)
    records=[]
    for path,h,slots,probes in sorted(inputs(),key=lambda r:max(r[2])):
        if digest(path)!=h:
            raise ValueError('source changed '+str(path))
        key=dict(code=digest(Path(__file__)),opencv=cv2.__version__,source=h,
                 slots=sorted(slots),probes=sorted(probes))
        dest=out/(h+'.json')
        if not dest.exists():
            child=subprocess.run([sys.executable,'-u',__file__,'worker',str(path)],
                                 input=json.dumps(key),capture_output=True,encoding='utf8',errors='replace')
            if child.returncode:
                raise RuntimeError(child.stderr)
            frames=json.loads(child.stdout)
            warnings=[]
            mode='init'
            for line in child.stderr.splitlines():
                if line.startswith('MODE '):
                    mode=line[5:]
                elif line.strip():
                    warnings.append(dict(mode=mode,message=line))
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(key=key,frames=frames,warnings=warnings)),encoding='utf8')
            tmp.replace(dest)
        data=json.loads(dest.read_text(encoding='utf8'))
        frames=data['frames']
        if data['key']!=key or {int(i) for i in frames}!=slots or {
                int(i) for i,r in frames.items() if 'seek' in r or 'seek_error' in r}!=probes:
            raise ValueError('stale or incomplete pixel audit')
        record=dict(name=path.name,source=h,unique_frames=len(slots),probes=len(probes),
                    differences=differences(frames),warnings=data['warnings'],report_sha256=digest(dest))
        records.append(record)
        print(len(records),path.name,len(slots),len(probes),len(record['differences']),len(record['warnings']),flush=True)
    report=dict(diagnostic_only=True,records=records,registry_sha256=digest(REG/'registry.sqlite'))
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    if sys.argv[1:]==[]:
        audit()
    elif sys.argv[1]=='worker':
        key=json.load(sys.stdin)
        print(json.dumps(inspect(Path(sys.argv[2]),set(key['slots']),set(key['probes']))))
