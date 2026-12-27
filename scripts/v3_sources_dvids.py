"""Public-domain DVIDS clips. Keep separate from all historical training and held-out inputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,re,time,shutil
import requests,cv2
from v3_sources import OUT,ROOT,digest,dump,now

D=OUT/'dvids'
CAT=Path(__file__).with_name('v3_dvids_catalog.json')


def media(row):
    if not row['rights'] or not re.fullmatch(r'https://www.dvidshub.net/video/[0-9]+/[a-z0-9-]+',row['url']):
        raise ValueError('unverified source')
    key=row['filename']
    if not re.fullmatch('DOD_[0-9]+',key):raise ValueError('invalid file')
    date=row['date'][-2:]+row['date'][:2]
    return f'https://d34w7g4gy10iej.cloudfront.net/video/{date}/{key}/{key}.mp4'


def segment(url,start,stop,total=None,tag=None):
    for i in range(4):
        try:
            headers={'Range':f'bytes={start}-{stop}'}
            if tag:headers['If-Match']=tag
            with requests.get(url,headers=headers,timeout=(10,45),stream=True) as r:
                r.raise_for_status()
                prefix=f'bytes {start}-{stop}/'
                value=r.headers.get('Content-Range','')
                if r.status_code!=206 or not value.startswith(prefix):raise ValueError('bad range')
                size=int(value[len(prefix):])
                etag=r.headers.get('ETag')
                if not etag or (total is not None and (total!=size or tag!=etag)):raise ValueError('changed remote')
                data=r.content
                if len(data)!=stop-start+1:raise OSError('truncated')
                return data,size,etag
        except OSError as exc:
            if i==3 or (getattr(exc,'response',None) is not None and exc.response.status_code<500):raise
            time.sleep(2**i)


def fetch(row,directory=D):
    uid=row['url'].split('/')[4]
    path=directory/(uid+'.mp4')
    record=path.with_suffix('.json')
    url=media(row)
    if record.exists():
        saved=json.loads(record.read_text())
        if saved['media']!=url or saved['sha256']!=digest(path):raise ValueError('local mismatch')
        return saved
    head,size,tag=segment(url,0,99)
    if head[4:8]!=b'ftyp' or size>1500<<20 or shutil.disk_usage(directory).free<30<<30:raise ValueError('size, type or reserve')
    part=path.with_suffix('.part')
    info=part.with_suffix('.remote.json')
    remote=dict(tag=tag,size=size,url=url)
    if part.exists() and json.loads(info.read_text())!=remote:raise ValueError('stale partial')
    dump(info,remote)
    with part.open('ab') as fp:
        while fp.tell()<size:
            start=fp.tell()
            fp.write(segment(url,start,min(size,start+(8<<20))-1,size,tag)[0])
            fp.flush()
    if part.stat().st_size!=size:raise ValueError('wrong size')
    cap=cv2.VideoCapture(str(part),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    fps=cap.get(5)
    expected=round(cap.get(7))
    count=0
    try:
        while cap.grab():count+=1
    finally:cap.release()
    hh,mm,ss=map(int,row['length'].split(':'))
    if not 10<=fps<=120 or count!=expected or abs(count/fps-(hh*3600+mm*60+ss))>1.5:
        raise ValueError(f'decode mismatch {count}/{expected} at {fps}')
    part.rename(path)
    result=dict(**row,media=url,sha256=digest(path),bytes=size,frames=count,fps=fps,seconds=count/fps,
                acquired=now(),path=path.relative_to(ROOT).as_posix(),license='public domain per DVIDS',
                status='pending_review',supervised=0,blind=0)
    dump(record,result)
    return result


def previous_ids(root):
    return {p.stem.split('.')[0] for p in root.rglob('*.mp4') if p.stem.split('.')[0].isdigit()}


def acquire(count=24,extra=False):
    folder=OUT/'dvids_extra' if extra else D
    catalog=CAT.with_name('v3_dvids_extra.json') if extra else CAT
    folder.mkdir(parents=True,exist_ok=True)
    existing=previous_ids(ROOT/'data/external')
    if extra:existing.update(previous_ids(OUT/'dvids'))
    rows=json.loads(catalog.read_text(encoding='utf-8-sig'))
    if len({r['url'].split('/')[4] for r in rows})!=len(rows):raise ValueError('duplicate video')
    def one(row):
        uid=row['url'].split('/')[4]
        try:
            if uid in existing:raise ValueError('already catalogued')
            result=fetch(row,folder)
        except (ValueError,OSError,cv2.error) as e:
            result=dict(**row,status='blocked',error=str(e)[:160])
        print(uid,result.get('frames',result.get('error')),flush=True)
        return result
    with ThreadPoolExecutor(3) as pool:
        results=list(pool.map(one,rows[:count]))
    dump(folder/'manifest.json',results)
    valid={r['sha256']:r for r in results if r['status']=='pending_review'}
    report=dict(unique=len(valid),attempted=len(results),supervised=0,blind=0,
                **{k:sum(x[k] for x in valid.values()) for k in ('bytes','frames','seconds')})
    print(report)
    dump(folder/'report.json',report)


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--extra',action='store_true')
    extra=ap.parse_args().extra
    acquire(None if extra else 24,extra)
