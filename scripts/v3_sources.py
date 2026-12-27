"""Download attributed Wikimedia originals into V3 isolation. No label generation."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
from urllib.parse import urlparse

import cv2
import requests

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/experiments/dual_v3/acquisition'
API='https://commons.wikimedia.org/w/api.php'
HEAD={'User-Agent':'DroneRescueResearch/3.0 (Water rescue dataset audit; Python requests)'}
RESERVE=25<<30
# Page IDs selected from outdoor swimming, indoor swimming, surfing and surfers.
GROUPS={
    'floating':[150469635], 'outdoor':[15840087,12616874,107657588,26756413],
    'beach_haifa':[15390688,15390689], 'outdoor_pool_20190913':[82141722,82141739],
    'butterfly':[182364832,182364833], 'pool_drills':[196544206,196544208,196544219,
        196544211,196544212,196544210,196544214,196544216,196544223],
    'funchal':[98292571], 'aerial_surf':[40111897], 'bat_galim':[30716067,30716157,30716219,30716577],
    'netanya':[18139750,18130394], 'surfing':[7499115,12600681,45011663,78942176,170634763],
    'dingle':[177799457,179863921], 'winter':[83866285]}
LICENSES={'CC0','Public domain','CC BY 3.0','CC BY-SA 3.0','CC BY-SA 4.0','CC BY 4.0'}
EXT={'.ogv','.webm','.mp4'}


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
    tmp.replace(path)


def digest(path,alg='sha256'):
    with path.open('rb') as f:
        return hashlib.file_digest(f,alg).hexdigest()


def discover():
    groups={k:g for g,ids in GROUPS.items() for k in ids}
    params=dict(action='query',format='json',pageids='|'.join(map(str,groups)),
                prop='imageinfo',iiprop='url|size|sha1|extmetadata|mime|timestamp',
                iiextmetadatafilter='LicenseShortName|LicenseUrl|Artist|Attribution|Credit|Restrictions')
    r=requests.get(API,headers=HEAD,params=params,timeout=45)
    r.raise_for_status()
    pages=r.json()['query']['pages']
    data=[]
    for k,g in groups.items():
        page=pages.get(str(k),{})
        if not page.get('imageinfo'):
            continue
        meta=page['imageinfo'][0]
        fields={n:x['value'] for n,x in meta['extmetadata'].items()}
        data.append(dict(pageid=k,topic=g,title=page['title'],source=meta['descriptionurl'],
                         url=meta['url'].split('?')[0],version=meta['timestamp'],sha1=meta['sha1'],
                         bytes=meta['size'],license=fields.get('LicenseShortName'),credits=fields,
                         mime=meta['mime'],queried=now()))
    if len(data)!=len(groups):
        raise ValueError('incomplete page metadata')
    dump(OUT/'sources.json',data)
    print(len(data),'sources',sum(d['bytes'] for d in data),'bytes')


def allowed(d):
    url=urlparse(d['url'])
    return (url.scheme=='https' and url.hostname=='upload.wikimedia.org'
            and d['license'] in LICENSES and (d['mime'].startswith('video/') or d['mime']=='application/ogg')
            and Path(url.path).suffix.lower() in EXT and 0<d['bytes']<=160<<20
            and not d['credits'].get('Restrictions'))


def fetch(d,folder):
    if not allowed(d):
        raise ValueError('licence, type or size outside batch')
    dst=folder/(str(int(d['pageid']))+Path(d['url']).suffix.lower())
    tmp=dst.with_suffix('.part')
    if dst.exists():
        if dst.stat().st_size!=d['bytes'] or digest(dst,'sha1')!=d['sha1']:
            raise ValueError('local original changed')
        return dst
    if shutil.disk_usage(folder).free<RESERVE+d['bytes']:
        raise ValueError('disk reserve')
    for attempt in range(4):
        try:
            n=tmp.stat().st_size if tmp.exists() else 0
            if n>=d['bytes']:
                if n==d['bytes'] and digest(tmp,'sha1')==d['sha1']:
                    tmp.replace(dst)
                    return dst
                n=0
            headers=dict(HEAD)
            if n:
                headers['Range']=f'bytes={n}-'
            with requests.get(d['url'],headers=headers,timeout=(12,60),stream=True) as r:
                r.raise_for_status()
                if r.status_code==206:
                    if r.headers.get('Content-Range')!=f"bytes {n}-{d['bytes']-1}/{d['bytes']}":
                        raise ValueError('invalid byte range')
                elif r.status_code==200:
                    n=0
                else:
                    raise ValueError('not an original')
                with tmp.open('ab' if n else 'wb') as f:
                    for block in r.iter_content(262144):
                        n+=len(block)
                        if n>d['bytes']:
                            raise ValueError('oversize')
                        f.write(block)
            if n!=d['bytes'] or digest(tmp,'sha1')!=d['sha1']:
                raise OSError('incomplete or SHA1 mismatch')
            tmp.replace(dst)
            return dst
        except (requests.RequestException,OSError) as e:
            if attempt==3 or (isinstance(e,requests.HTTPError) and e.response.status_code in (403,404,410,429)):
                raise
            time.sleep(2**attempt)


def acquire():
    folder=OUT/'media'
    folder.mkdir(exist_ok=True)
    rows=[]
    paused=False
    for d in json.loads((OUT/'sources.json').read_text(encoding='utf8')):
        try:
            if paused:
                raise ValueError('provider rate limit, download queue paused')
            p=fetch(d,folder)
            d.update(path=p.relative_to(ROOT).as_posix(),sha256=digest(p),
                     acquired=datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).isoformat(),
                     status='pending_review',approved=False,blind=False)
        except (ValueError,OSError) as e:
            d.update(status='blocked',error=str(e))
            if getattr(getattr(e,'response',None),'status_code',None)==429:
                paused=True
        print(d['pageid'],d['status'],d.get('error',''),flush=True)
        rows.append(d)
        dump(OUT/'downloads.json',rows)
    deduplicate()


def deduplicate():
    rows=json.loads((OUT/'downloads.json').read_text(encoding='utf8'))
    known={}
    for p in (ROOT/'data/external').rglob('*'):
        if p.suffix.lower() in EXT|{'.avi','.mov','.mkv','.m4v','.ogg'}:
            known.setdefault(p.stat().st_size,[]).append(p)
    seen={}
    for d in rows:
        if not d.get('path'):
            continue
        p=ROOT/d['path']
        h=digest(p)
        if h!=d['sha256']:
            raise ValueError('changed original')
        for legacy in known.get(d['bytes'],[]):
            if digest(legacy)==h:
                seen[h]=str(legacy)
                break
        if h in seen:
            d.update(status='duplicate',duplicate_of=seen[h])
            continue
        seen[h]=str(p)
        cap=cv2.VideoCapture(str(p))
        try:
            fps=cap.get(cv2.CAP_PROP_FPS)
            count=0
            while cap.grab():
                count+=1
            if not count or not fps>0:
                d.update(status='decode_failed')
            else:
                d.update(frames=count,fps=fps,seconds=count/fps)
        finally:
            cap.release()
    (OUT/'manifest.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf8')
    valid=[d for d in rows if d['status']=='pending_review']
    report=dict(counts=dict(Counter(d['status'] for d in rows)),approved=0,blind=0,
                bytes=sum(d['bytes'] for d in valid),raw_frames=sum(d['frames'] for d in valid),
                approximate_seconds=sum(d['seconds'] for d in valid),verified=now(),
                limitation='Exact file hashes vs data/external only. No approved roles, sessions, frame labels or split.')
    sea=OUT/'sea/report.json'
    if sea.exists():
        report['sea']=json.loads(sea.read_text())
    report['catalogued']=len(json.loads((OUT/'sources.json').read_text()))
    report['not_attempted']=report['catalogued']-len(rows)+sum(
        r.get('error')=='provider rate limit, download queue paused' for r in rows)
    report['malta']='see malta/manifest.json if available, otherwise no new cached members'
    similarity=OUT/'sea/similarity.json'
    sea_manifest=OUT/'sea/manifest.jsonl'
    if similarity.exists() and sea_manifest.exists() and similarity.stat().st_mtime>=sea_manifest.stat().st_mtime:
        report['sea_cross_library']=json.loads(similarity.read_text(encoding='utf8'))
    dump(OUT/'report.json',report)
    print(report)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['discover','acquire','deduplicate','status'])
    p.add_argument('--provider',choices=['commons','sea','malta','kaggle','dvids'],default='commons')
    p.add_argument('--count',type=int)
    p.add_argument('--seconds',type=int,default=900,help='SeaDronesSee queue deadline, in-flight requests finish')
    a=p.parse_args(argv)
    if a.count is not None and a.count<1:
        p.error('positive count required')
    if a.action=='acquire' and a.provider=='kaggle':
        from v3_kaggle import acquire as download_candidates
        from v3_kaggle_audit import main as audit_candidates
        download_candidates()
        audit_candidates()
        return
    if a.action=='acquire' and a.provider!='commons':
        import importlib
        provider=importlib.import_module('v3_sources_'+a.provider)
        if a.provider=='dvids':
            return provider.acquire(a.count or 24)
        if a.provider=='sea':
            provider.acquire(a.count or 256,a.seconds)
        else:
            provider.acquire(a.count or 3)
        if (OUT/'downloads.json').exists():
            deduplicate()
        return
    OUT.mkdir(parents=True,exist_ok=True)
    if a.action=='status':
        print((OUT/'report.json').read_text() if (OUT/'report.json').exists() else 'pending')
    else:
        {'discover':discover,'acquire':acquire,'deduplicate':deduplicate}[a.action]()


if __name__=='__main__':
    main()
