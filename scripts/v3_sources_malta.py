"""Read individual CC BY SWIM2 members via range requests and CRC-checked ZIP."""
import html
import json
from pathlib import Path
import re
import shutil
import zipfile

import cv2
import requests
from acquire_research import RemoteZip
from v3_sources import OUT,ROOT,HEAD,RESERVE,digest,dump,now


def acquire(count=3):
    folder=OUT/'malta'
    cache=folder/'chunks'
    cache.mkdir(parents=True,exist_ok=True)
    parts=[]
    for rid in [19882319,19912136]:
        url='https://zenodo.org/records/'+str(rid)
        r=requests.get(url,headers=HEAD,timeout=30)
        r.raise_for_status()
        data=json.loads(html.unescape(re.findall(r"data-record='(.+?)'",r.text)[0]))
        if data['metadata']['rights'][0]['id']!='cc-by-4.0':
            raise ValueError('license')
        dump(folder/f'{rid}.json',data)
        for f in data['files']['entries'].values():
            parts.append((url+'/files/'+requests.utils.quote(f['key']),f['size']))
    names={x.name for x in (ROOT/'data/external').rglob('*.mp4')}
    for fn in ['verified_downloads.json','source.json']:
        record=json.loads((ROOT/'data/external/malta_swimming_sample'/fn).read_text())
        names.update(Path(r['member']).name for r in record.get('clips',record.get('samples',[])))
    with zipfile.ZipFile(RemoteZip(parts,cache)) as z:
        candidates=sorted([r for r in z.infolist() if r.filename.lower().endswith('.mp4')
                           and 'ABOVE' in r.filename.upper() and Path(r.filename).name not in names
                           and r.file_size<=400<<20],key=lambda r:r.file_size)
        dump(folder/'available.json',[(x.filename,x.file_size) for x in candidates])
        print(len(candidates),[(x.filename,x.file_size) for x in candidates[:4]],flush=True)
        rows=[]
        for x in candidates[:count]:
            if shutil.disk_usage(folder).free<RESERVE+3*x.file_size:
                raise OSError('disk reserve')
            p=folder/Path(x.filename).name
            if not p.exists():
                raw=z.read(x)
                with p.open('xb') as f:
                    f.write(raw)
            import zlib
            if zlib.crc32(p.read_bytes())!=x.CRC:
                raise ValueError('CRC mismatch')
            cap=cv2.VideoCapture(str(p))
            frames=0
            while cap.grab():
                frames+=1
            fps=cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            if not frames or fps<=0:
                raise ValueError('decode')
            row=dict(member=x.filename,path=p.relative_to(ROOT).as_posix(),source=parts,license='CC BY 4.0',
                     attribution='Camilleri et al., SWIM2 ONLY, University of Malta. See both record metadata files.',
                     sha256=digest(p),crc=x.CRC,bytes=x.file_size,frames=frames,fps=fps,seconds=frames/fps,
                     status='pending_review',approved=False,blind=False,group='malta:held_together',verified=now())
            print(p,frames,flush=True)
            rows.append(row)
            dump(folder/'manifest.json',rows)


if __name__=='__main__':
    acquire()
