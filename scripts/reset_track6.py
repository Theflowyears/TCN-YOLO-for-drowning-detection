"""Acquire Wikimedia Commons source bytes in quarantine; no role labels or training."""
from v3_sources import HEAD,ROOT,OUT,API,now,digest,dump
import shutil,requests,hashlib,json,cv2,time
from pathlib import Path
D=OUT/'track6'
PINS={'107657588':('f74c1ab9efcbc93aeaee1e64ad3918ecab6b9a84','CC0','Sillerkiil'),
      '84808732':('860771375352a972043ae8e19f15e54bd616c69e','CC BY 3.0','SIGMA, Vimeo 148655659')}
def sha1(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha1').hexdigest()
def acquire(uid,x):
    i=x['imageinfo'][0]
    h,lic,credit=PINS[uid]
    assert h==i['sha1'] and lic==i['extmetadata']['LicenseShortName']['value']
    size=i['size']
    assert i['url'].startswith('https://upload.wikimedia.org/') and size<=900<<20
    dest=D/(uid+'.webm')
    for root in (ROOT/'data/external',OUT):
        for p in root.rglob('*.webm'):
            if p!=dest and p.stat().st_size==size and sha1(p)==h:raise ValueError('already available '+str(p))
    if not dest.exists():
        part=dest.with_suffix('.part')
        if shutil.disk_usage(D).free<(30<<30)+size:raise ValueError('reserve')
        with part.open('ab') as o:
            while o.tell()<size:
                a=o.tell();b=size-1
                for trial in range(4):
                    try:
                        with requests.get(i['url'],headers={**HEAD,'Range':f'bytes={a}-{b}'},stream=True,timeout=(10,90)) as r:
                            r.raise_for_status()
                            if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {a}-{b}/{size}':raise ValueError('unexpected range')
                            raw=r.content
                            if len(raw)!=b-a+1:raise OSError('short read')
                        break
                    except OSError as e:
                        if trial==3:raise
                        if getattr(e,'response',None) is not None and e.response.status_code==429:
                            delay=e.response.headers.get("Retry-After","120")
                            time.sleep(max(int(delay) if delay.isdigit() else 120,120*(trial+1)))
                            continue
                        if getattr(e,'response',None) is not None and e.response.status_code<500:raise
                        time.sleep(2**trial)
                o.write(raw);o.flush()
        if sha1(part)!=h:raise ValueError('publisher hash')
        part.rename(dest)
    if sha1(dest)!=h:raise ValueError('local mismatch')
    cap=cv2.VideoCapture(str(dest),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    fps=cap.get(5);n=0
    try:
        while cap.grab():n+=1
    finally:cap.release()
    if not n or fps<=0 or abs(n/fps-i['duration'])>2:raise ValueError(f'decode check {n} {fps}')
    return dict(uid=uid,source=i['descriptionurl'],url=i['url'],version=i['timestamp'],path=dest.relative_to(ROOT).as_posix(),
                sha1=h,sha256=digest(dest),frames=n,fps=fps,seconds=i['duration'],bytes=size,license=lic,
                credit=credit,acquired=now(),status='pending_review',approved=False,blind=False,roles=None,track_ids=None)
def main():
    D.mkdir(exist_ok=True)
    r=requests.get(API,params=dict(action='query',pageids='|'.join(PINS),prop='imageinfo',iiprop='url|size|sha1|extmetadata|timestamp',format='json'),headers=HEAD,timeout=20)
    r.raise_for_status()
    pages=r.json()['query']['pages']
    dump(D/'evidence.json',pages)
    rows=[]
    for uid in PINS:
        try:row=acquire(uid,pages[uid])
        except Exception as e:row=dict(uid=uid,status='blocked',error=str(e))
        rows.append(row);print(row,flush=True)
        dump(D/'manifest.json',rows)
    dump(D/'report.json',dict(complete=sum(x['status']=='pending_review' for x in rows),excluded={'146155616':'external attribution review pending'},frames=sum(x.get('frames',0) for x in rows),approved_frames=0,blind=0,note='Check identity continuity, licensing and group overlap before SSL. No role truth.'))
if __name__=='__main__':main()
