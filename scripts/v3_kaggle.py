"""Download public candidate archives, preserving publisher metadata. No automatic enrollment."""
import requests,zipfile,hashlib,shutil,time,json,datetime
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

BASE='https://www.kaggle.com/api/v1/datasets/'
OUT=Path('outputs/experiments/dual_v3/acquisition/kaggle')
DATA={'deeprescue/drowning-dataset':'CC0: Public Domain',
      'usman34/hydrovigilance-uav-flood-vision-dataset':'MIT',
      'nvbangg/yolo-drowning-dataset':'MIT',
      'nikolasgegenava/sard-search-and-rescue':'MIT'}


def download(url,p):
    with requests.get(url,headers={'Range':'bytes=0-0'},timeout=30,stream=True) as response:
        response.raise_for_status()
        if response.status_code!=206:raise ValueError('range unsupported')
        total=int(response.headers['Content-Range'].split('/')[-1])
        endpoint=response.url
        etag=response.headers['ETag']
    key=hashlib.sha256(etag.encode()).hexdigest()[:16]
    partial=p.with_suffix('.'+key+'.partial')
    start=partial.stat().st_size if partial.exists() else 0
    if start>total:raise ValueError('invalid partial length')
    step=8*1024**2
    def part(a):
        b=min(a+step,total)-1
        for i in range(3):
            try:
                r=requests.get(endpoint,headers={'Range':f'bytes={a}-{b}','If-Match':etag},timeout=40)
                r.raise_for_status()
                if (r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {a}-{b}/{total}'
                    or len(r.content)!=b-a+1 or r.headers.get('ETag')!=etag):
                    raise ValueError('inconsistent range')
                return r.content
            except requests.RequestException as e:
                if i==2 or (e.response is not None and e.response.status_code<500):raise
                time.sleep(2**i)
    with partial.open('ab') as out,ThreadPoolExecutor(3) as pool:
        for a in range(start,total,step*6):
            for chunk in pool.map(part,range(a,min(total,a+step*6),step)):out.write(chunk)
            out.flush()
            print(p.parent.name,out.tell(),total,flush=True)
    with zipfile.ZipFile(partial) as z:
        if z.testzip():raise ValueError('failed CRC')
    partial.replace(p)


def fetch(ref):
    d=OUT/ref.replace('/','_')
    d.mkdir(parents=True,exist_ok=True)
    meta=requests.get(BASE+'view/'+ref,timeout=30)
    meta.raise_for_status()
    info=meta.json()
    if info['licenseName']!=DATA[ref] or info['ref']!=ref or info['isPrivate']:raise ValueError('scope changed')
    v=info['currentVersionNumber']
    url=BASE+'download/'+ref+'?datasetVersionNumber='+str(v)
    p=d/f'v{v}.zip'
    ledger=p.with_suffix('.json')
    if p.exists() and ledger.exists():
        prior=json.loads(ledger.read_text())
        with p.open('rb') as f:
            if prior['ref']!=ref or prior['version']!=v or hashlib.file_digest(f,'sha256').hexdigest()!=prior['sha256']:
                raise ValueError('cached archive mismatch')
        return
    p.with_suffix('.metadata.json').write_bytes(meta.content)
    if not p.exists():
        if shutil.disk_usage(d).free<30*1024**3+int(info['totalBytes']):raise RuntimeError('disk reserve')
        download(url,p)
    with zipfile.ZipFile(p) as z:
        if z.testzip():raise ValueError('bad CRC')
        entries=z.namelist()
        counts=Counter((Path(x).parent.as_posix(),Path(x).suffix) for x in entries)
        print(ref,len(entries),counts.most_common(10),flush=True)
        for name in entries:
            if Path(name).name.lower().startswith('readme'):print(z.read(name)[:600])
    with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    report=dict(ref=ref,version=v,url=url,license_hint=DATA[ref],bytes=p.stat().st_size,
                sha256=h,entries=len(entries),acquired=datetime.datetime.fromtimestamp(
                p.stat().st_mtime,datetime.timezone.utc).isoformat(),approved=0,blind=0)
    p.with_suffix('.json').write_text(json.dumps(report,indent=2))


def acquire():
    with ThreadPoolExecutor(2) as pool:list(pool.map(fetch,DATA))


if __name__=='__main__':
    acquire()
