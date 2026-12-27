"""Import independent review decisions as an append-only history. Never sign old model windows."""
import json
from pathlib import Path
from datetime import datetime,timezone
from v3_review_media import sha,OUT,ROOT,build
import hashlib
import random


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def required_text(value):
    if not isinstance(value,str) or not value.strip():
        raise ValueError('missing review evidence')
    return value.strip()


def validate(segment,start,stop):
    a,b=segment['start'],segment['stop']
    if type(a)!=int or type(b)!=int or not start<=a<b<=stop:
        raise ValueError('invalid segment or overlap')
    required_text(segment['person'])
    behavior=segment['behavior']
    if behavior not in {f'P{i:02}' for i in range(1,11)}|{f'N{i:02}' for i in range(1,13)}|{'unknown'}:
        raise ValueError('unknown behavior')
    roles={'normal':{'swimmer','rescuer','crew','background'},'distress':{'victim'},'unknown':{'unknown'}}
    if segment['role'] not in roles.get(segment['state'],set()):
        raise ValueError('role and state mismatch')
    if type(segment['occluded'])!=bool:
        raise ValueError('invalid occlusion flag')
    if segment['occluded'] and segment['state']!='unknown':
        raise ValueError('mask occlusion from label loss')
    return b


def decision(db,row,votes):
    verdicts={digest([v['outcome'],v['segments']]) for v in votes}
    if len(verdicts)!=1:
        return 'pending_review'
    v=votes[0]
    segments=v['segments']
    known={s['state'] for s in segments}-{'unknown'}
    extra=(row['batch'] in ('R01','R02') or row['proposed_role'] in ('proxy_float','drill')
           or any(x['coexist'] for x in votes) or 'distress' in known
           or any(s['role']=='rescuer' for s in segments))
    # Seeded 20% QA sample drawn independently of decisions.
    ids=[s[0] for s in db.execute("SELECT id FROM Tracks WHERE batch NOT IN ('R01','R02') AND proposed_role NOT IN ('proxy_float','drill') ORDER BY id")]
    extra=extra or row['id'] in random.Random(42).sample(ids,(len(ids)+4)//5)
    if extra and len(votes)<2:
        return 'pending_review'
    if v['outcome']!='annotated':
        return v['outcome']
    if not known:
        return 'pending_review'
    return 'human_verified' if 'distress' in known else 'verified_negative'


def accept(db,item,media=OUT,verified=None):
    if verified is None:
        verified={}
    def file_sha(path):
        path=Path(path)
        stamp=path.stat()
        key=(path,stamp.st_size,stamp.st_mtime_ns)
        if key not in verified:
            verified[key]=sha(path)
        return verified[key]
    row=db.execute('SELECT * FROM Tracks JOIN Sources ON source_sha256=sha WHERE id=?',(item['track'],)).fetchone()
    if not row or item['source_sha256']!=row['sha'] or file_sha(row['path'])!=row['sha']:
        raise ValueError('source mismatch')
    reviewer=required_text(item['reviewer']).casefold()
    required_text(item['evidence'])
    if item.get('outcome') not in ('annotated','pending_review','ssl_only','rejected'):
        raise ValueError('unknown outcome')
    if item['outcome'] in ('annotated','ssl_only'):
        required_text(item.get('rights_evidence'))
    if type(item['coexist'])!=bool or not isinstance(item['segments'],list):
        raise ValueError('invalid review')
    clip=json.loads((media/'media.json').read_text())[row['id']]
    if (clip['source_sha256']!=row['sha'] or clip['clip_sha256']!=item['clip_sha256'] or
            file_sha(media/clip['file'])!=clip['clip_sha256']):
        raise ValueError('review proxy changed')
    start=clip['start']
    for s in item['segments']:
        start=validate(s,start,clip['end'])
    if bool(item['segments'])!=(item['outcome']=='annotated'):
        raise ValueError('missing or unexpected segments')
    revision=item['revision']
    last=db.execute('SELECT COALESCE(MAX(revision),0) FROM Reviews WHERE track=?',(row['id'],)).fetchone()[0]
    if type(revision)!=int or not max(last,1)<=revision<=last+1:
        raise ValueError('stale or skipped revision')
    if revision>last and last and not item.get('revision_reason','').strip():
        raise ValueError('revision reason required')
    payload=json.dumps(item,ensure_ascii=False,allow_nan=False)
    db.execute('INSERT INTO Reviews(track,revision,reviewer,payload,digest,created) VALUES(?,?,?,?,?,?)',
               (row['id'],revision,reviewer,payload,digest(item),datetime.now(timezone.utc).isoformat()))
    votes=[json.loads(x[0]) for x in db.execute('SELECT payload FROM Reviews WHERE track=? AND revision=?',(row['id'],revision))]
    state=decision(db,row,votes)
    db.execute('UPDATE Tracks SET status=? WHERE id=?',(state,row['id']))
    if state in ('human_verified','verified_negative'):
        for s in item['segments']:
            db.execute('INSERT OR IGNORE INTO Events VALUES(?,?,?,?,?,?,?,?,?)',
                       (row['id'],revision,s['start'],s['stop'],s['person'],s['role'],s['behavior'],s['state'],s['occluded']))
    return state


def align_fast_video(source,clip):
    """Find the edit-list offset between the original OpenCV seek clock and full proxy."""
    import cv2
    import numpy as np
    raw=cv2.VideoCapture(str(source))
    proxy=cv2.VideoCapture(str(OUT/clip['file']))
    def image(cap):
        ok,f=cap.read()
        if not ok:
            raise ValueError('could not align high-FPS file')
        return cv2.resize(f,(120,68),interpolation=cv2.INTER_AREA).astype(np.float32)
    try:
        losses=[]
        for i in (0,620,1300):
            raw.set(1,i+clip['start'])
            reference=image(raw)
            proxy.set(1,i)
            losses.append([np.abs(image(proxy)-reference).mean() for _ in range(180)])
        offset=int(np.argmin(np.mean(losses,axis=0)))
        if offset==179 or np.mean(losses,axis=0)[offset]>18:
            raise ValueError('high FPS edit-list mapping unverified')
        return offset
    finally:
        raw.release()
        proxy.release()


def export_ui(db):
    if not (OUT/'media.json').is_file():
        build()
    media=json.loads((OUT/'media.json').read_text())
    checked=set()
    rows=[]
    offsets={}
    for row in db.execute('SELECT * FROM Tracks JOIN Sources ON source_sha256=sha ORDER BY batch,id'):
        i=row['id']
        clip=media[i]
        if clip['source_sha256']!=row['source_sha256']:
            raise ValueError('source/proxy mismatch')
        if clip['file'] not in checked:
            if sha(OUT/clip['file'])!=clip['clip_sha256']:
                raise ValueError('proxy checksum')
            checked.add(clip['file'])
            if clip['fps']>100:
                offsets[clip['file']]=align_fast_video(row['path'],clip)
        offset=offsets.get(clip['file'],0)
        if row['stop']>clip['start']+clip['proxy_frames']-offset:
            raise ValueError('source timing exceeds available media')
        reviews=db.execute('SELECT revision,payload FROM Reviews WHERE track=? ORDER BY revision DESC',(i,)).fetchall()
        rev=reviews[0][0] if reviews else 1
        votes=[json.loads(r[1]) for r in reviews if r[0]==rev]
        conflict=len({digest([v['outcome'],v['segments']]) for v in votes})>1
        rows.append(dict(**clip,id=i,offset=offset,anchors=json.loads(row['anchors']),first=row['first'],stop=row['stop'],
                         revision=rev,review_count=len(votes),conflict=conflict,pending=row['status']=='pending_review'))
    (OUT/'offsets.json').write_text(json.dumps(offsets,indent=2))
    template=(ROOT/'web-ui/review-v3.html').read_text(encoding='utf-8-sig')
    (OUT/'index.html').write_text(template.replace('/*RECORDS*/[]',json.dumps(rows,allow_nan=False)),encoding='utf-8')
    print(len(rows),'tracks',len(checked),'clips')

