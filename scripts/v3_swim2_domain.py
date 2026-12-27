"""Reconcile SWIM2 copies and screen actual camera domain without behavior labels."""
from collections import Counter,defaultdict
from pathlib import Path
from unittest.mock import patch
import re,zlib
import cv2
import numpy as np
import v3_water_context as water
from run_v3 import O,read,sha
from v3_sources import dump

SAMPLE=Path('data/external/malta_swimming_sample')
EXTRA=Path('data/external/rescue_v2_candidates/malta/30m')
DEST=O/'acquisition/malta/domain'
PROMPTS=['underwater photograph of a swimmer in a pool',
         'a view underwater of swimming pool floor and submerged lane ropes',
         'a swimming pool seen from below the water surface',
         'a swimmer photographed above the water in an outdoor pool',
         'outdoor swimming pool with sky and stadium seats',
         'an above water view of a swimming pool and buildings']


def domain(scores):
    s=np.asarray(scores)
    if s.shape!=(5,6) or not np.isfinite(s).all():raise ValueError('incomplete domain evidence')
    margin=s[:,:3].max(1)-s[:,3:].max(1)
    if sum(margin>.01)>=4 and min(margin)>=-.01:return 'underwater'
    if sum(margin<-.01)>=4 and max(margin)<=.01:return 'surface'
    return 'uncertain'


def identify(member):
    prefix,style,folder,name=member.split('/')
    r=re.fullmatch(r'DIVE_(P[0-9]+)_(FLY|BREAST|BACK|FREE)_(ABOVE|UNDER|SIDE|SIDE_UNDERWATER)_([0-9]{8})_([0-9]+)\.?_SWIM2.MP4',name)
    if prefix!='Swim2 ONLY' or folder not in ('Above','Under') or not r:raise ValueError(member)
    person,stroke,camera,date,take=r.groups()
    if style!={'FLY':'Butterfly','BREAST':'Breaststroke','BACK':'Backstroke','FREE':'Freestyle'}[stroke]:
        raise ValueError('conflicting stroke metadata')
    return dict(actor=person,day=date,take=take,stroke=stroke,camera=camera,
                folder='surface' if folder=='Above' else 'underwater',
                recording='/'.join([person,date,stroke,take]))


def inventory():
    old=read(SAMPLE/'source.json')
    second=read(SAMPLE/'verified_downloads.json')
    if old['license']!='CC BY 4.0' or second['license']!=old['license']:raise ValueError('license drift')
    catalog=set(read(EXTRA/'catalog.json'))
    records={}
    seen={}
    for base,items in [(SAMPLE,old['samples']),(SAMPLE,second['clips']),
                       (EXTRA,[read(p) for p in sorted(EXTRA.glob('*.MP4.json'))])]:
        for r in items:
            m,h=r['member'],r['sha256']
            p=base/r['file']
            if (m not in catalog or p.parent!=base or not p.is_file() or not p.name.endswith(m.split('/')[-1])
                    or seen.setdefault(m,h)!=h or r.get('license','cc-by-4.0')!='cc-by-4.0'):
                raise ValueError('inconsistent archive metadata')
            d=records.setdefault(h,dict(source=h,member=m,paths=[],**identify(m)))
            if d['member']!=m:raise ValueError('conflicting original')
            if str(p) not in d['paths']:d['paths'].append(str(p))
            if 'crc32' in r or 'crc' in r:
                crc=int(r['crc32'],16) if 'crc32' in r else r['crc']
                if d.setdefault('crc',crc)!=crc:raise ValueError('CRC conflict')
    return records


def sample(path):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    frames=[]
    images=[]
    try:
        n=int(cap.get(7))
        fps=cap.get(5)
        if n<10 or not 10<=fps<=240:raise ValueError('invalid video')
        for j in (1,3,5,7,9):
            f=n*j//10
            if not cap.set(1,f):raise ValueError('seek failed')
            ok,image=cap.read()
            if not ok or abs(cap.get(1)-f-1)>.1:raise ValueError('frame mismatch')
            frames.append(f)
            images.append(cv2.cvtColor(cv2.resize(image,(224,224),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
    finally:cap.release()
    return frames,images


def run():
    cv2.setNumThreads(1)
    DEST.mkdir(parents=True,exist_ok=True)
    records=inventory()
    with patch.object(water,'PROMPTS',PROMPTS):encode=water.encoder()
    rows=[]
    for h,d in records.items():
        for p in d['paths']:
            if sha(p)!=h:raise ValueError('changed original '+p)
        path=Path(d['paths'][0])
        with path.open('rb') as stream:
            crc=0
            while block:=stream.read(1048576):crc=zlib.crc32(block,crc)
        if crc!=d['crc']:raise ValueError('bad archive member')
        dest=DEST/(h+'.json')
        key=dict(source=h,model=water.REV,code=sha(__file__),encoder=sha(water.__file__))
        if not dest.exists():
            frames,imgs=sample(path)
            dump(dest,dict(key=key,frames=frames,scores=encode(imgs).tolist()))
        c=read(dest)
        if c['key']!=key or len(set(c['frames']))!=5:raise ValueError('stale domain cache')
        estimate=domain(c['scores'])
        action='quarantine' if estimate!=d['folder'] else 'candidate_only'
        rows.append(dict(**d,estimate=estimate,action=action,evidence=sha(dest)))
        print(d['recording'],d['folder'],estimate,action,flush=True)
    dump(DEST/'report.json',dict(code=sha(__file__),rows=rows,counts=Counter(r['action'] for r in rows),
        copies=sum(len(r['paths']) for r in rows),unique=len(rows),recordings=len(set(r['recording'] for r in rows)),
        prompts=PROMPTS,diagnostic_only=True,approved_frames=0,blind=0))
    

if __name__=='__main__':run()
