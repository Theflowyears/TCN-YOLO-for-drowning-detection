"""Cross-check acquired images and YOLO text against the pinned HF objects."""
import hashlib
import json
from pathlib import Path
from collections import Counter
from v3_sources_sea import BASE,REV,REPO,get
from v3_sources import OUT,ROOT,dump,digest


def upstream(folder):
    dst=folder/'upstream_blobs.json'
    if not dst.exists():
        info=json.loads(get(f'https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true'))
        if info.get('sha')!=REV:
            raise ValueError('catalog revision')
        dump(dst,dict(revision=REV,files={x['rfilename']:dict(size=x['size'],blob=x['blobId'],
                    sha256=x.get('lfs',{}).get('sha256')) for x in info['siblings'] if '/train/' in x['rfilename']}))
    data=json.loads(dst.read_text())
    if data['revision']!=REV:
        raise ValueError('wrong revision')
    return data['files']


def verify_file(path,entry,expected):
    if path.stat().st_size!=entry['size']:
        raise ValueError('wrong upstream file size')
    if entry['sha256']:
        # Caller also validates current file contents in similarity or download audit.
        if entry['sha256']!=expected:
            raise ValueError('upstream SHA-256 mismatch')
    else:
        data=path.read_bytes()
        if hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=entry['blob']:
            raise ValueError('upstream Git blob mismatch')
        if hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError('mismatch in local sidecar')


def verify(folder,rows):
    files=upstream(folder)
    history=ROOT/'outputs/experiments/joint_1216/detection_v8'
    val={}
    for split in ('aerial','surface'):
        for name in (history/(split+'_val.txt')).read_text(encoding='utf-8-sig').splitlines():
            val[digest(Path(name))]=name
    duplicates=[]
    counts=Counter()
    for r in rows:
        path=ROOT/r['path']
        for url,p,h in [(r['url'],path,r['sha256']),(r['label_url'],path.with_suffix('.txt'),r['label_sha256'])]:
            if not url.startswith(BASE):
                raise ValueError('incorrect remote')
            entry=files[url[len(BASE):]]
            verify_file(p,entry,h)
            counts['lfs_sha256' if entry['sha256'] else 'git_blob_sha1']+=1
        if r['sha256'] in val:
            duplicates.append([r['path'],val[r['sha256']]])
    status=dict(revision=REV,upstream_verified=dict(counts),validation_unique=len(val),validation_overlap=duplicates)
    dump(folder/'upstream_verified.json',status)
    return status


if __name__=='__main__':
    folder=OUT/'sea'
    rows=[r for r in map(json.loads,(folder/'manifest.jsonl').read_text().splitlines()) if r['status']=='pending_review']
    for r in rows:
        if digest(ROOT/r['path'])!=r['sha256']:
            raise ValueError('changed image')
    print(verify(folder,rows))
