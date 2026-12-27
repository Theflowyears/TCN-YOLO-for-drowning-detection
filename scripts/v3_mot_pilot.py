"""Collect train-only contiguous MOT samples, no validation or test pixels."""
from collections import Counter,defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import zipfile
from PIL import Image
from io import BytesIO
from v3_mot_ranges import Remote,fetch,ETAG
from v3_sea_mot import annotations,PIN,DEST,ZIP,LABEL,REV,hashlib,shutil,json,datetime,timezone

TAIL='a7d30f4430296714e05be15d0c3c3aa3b7e7ba21c4f69e61d9bbde83346d38cb'


def plan(d,length=64):
    frames={x['id']:x for x in d['images']}
    tracks={x['id']:x for x in d['tracks']}
    if len(frames)!=len(d['images']) or len(tracks)!=len(d['tracks']):raise ValueError('duplicate record')
    people=defaultdict(dict)
    blocked=set()
    for r in d['annotations']:
        i=r['image_id']
        f=frames[i]
        k=r['track_id']
        t=tracks[k]
        if f['video_id']!=r['video_id'] or r['video_id']!=t['video_id'] or t['category_id']!=r['category_id']:
            raise ValueError('wrong track ownership')
        if r['category_id'] not in (1,2):continue
        x,y,w,h=r['bbox']
        if k in people[i] or not (0<=x<x+w<=f['width'] and 0<=y<y+h<=f['height']):
            blocked.add(i)
        people[i][k]=[x/f['width'],y/f['height'],(x+w)/f['width'],(y+h)/f['height']]
    videos=defaultdict(list)
    for i,f in frames.items():
        if i in blocked:continue
        if f['source']['frame_no']!=f['frame_index'] or f['file_name']!=str(i)+'.png':
            raise ValueError('source mismatch')
        videos[f['video_id']].append(dict(id=i,frame=f['frame_index'],stamp=f['date_time'],people=people[i],
            size=[f['width'],f['height']],source=f['source']['video']))
    clips=[]
    for vid,seq in sorted(videos.items()):
        seq.sort(key=lambda r:r['frame'])
        run=[]
        options=[]
        for f in seq:
            if run:
                prev=run[-1]
                dt=(datetime.fromisoformat(f['stamp'])-datetime.fromisoformat(prev['stamp'])).total_seconds()
                if f['frame']!=prev['frame']+1 or not .02<=dt<=.05 or f['source']!=prev['source']:run=[]
            run.append(f)
            if len(run)>=length:
                segment=run[-length:]
                if all(x['people'] for x in segment):
                    options.append(segment)
        if options:
            # Fixed, label-only stratification. Prefer simultaneous targets and then earliest interval.
            best=max(options,key=lambda s:sum(len(r['people'])>1 for r in s))
            clips.append(dict(video=vid,day=best[0]['stamp'][:10],frames=best))
    return dict(annotation_sha256=PIN,revision=REV,url=LABEL,media=ZIP,etag=ETAG,
        license_hint='mirror CC BY-NC 4.0, embedded Unknown',diagnostic_only=True,approved_frames=0,blind=0,
        blocked_frames=sorted(blocked),videos=len(videos),tracks=sum(t['category_id'] in (1,2) for t in tracks.values()),
        unique_frames=len(frames),clips=clips)


def collect():
    result=plan(annotations())
    folder=DEST/'frames'
    folder.mkdir(exist_ok=True)
    if hashlib.sha256((DEST/'central.bin').read_bytes()).hexdigest()!=TAIL:raise ValueError('changed directory')
    wanted={r['id']:r for c in result['clips'] for r in c['frames']}
    with zipfile.ZipFile(Remote()) as z:
        members=[z.getinfo(f'Compressed/train/{i}.jpg') for i in wanted]
    groups=[]
    for m in sorted(members,key=lambda m:m.header_offset):
        start=m.header_offset
        end=start+m.compress_size+512
        if m.file_size>8<<20:raise ValueError('oversized JPEG')
        if not groups or start>groups[-1][1] or end-groups[-1][0]>8<<20:
            groups.append([start,end,[]])
        groups[-1][1]=end
        groups[-1][2].append(m)
    print('clips',len(result['clips']),'frames',len(wanted),'ranges',len(groups),'bytes',sum(b-a for a,b,_ in groups),flush=True)
    def one(group):
        import zlib,struct
        a,b,items=group
        if shutil.disk_usage(folder).free<26<<30:raise ValueError('reserve')
        remote=Remote()
        rows=[]
        for m in items:
            uid=int(Path(m.filename).stem)
            path=folder/f'{uid}.jpg'
            if not path.exists():
                if not remote.buf:
                    remote.buf=fetch(a,b)
                    remote.start=a
                offset=m.header_offset-a
                n,x=struct.unpack_from('<HH',remote.buf,offset+26)
                if (remote.buf[offset:offset+4]!=b'PK\x03\x04' or
                    remote.buf[offset+30:offset+30+n]!=m.filename.encode() or
                    m.compress_type not in (zipfile.ZIP_DEFLATED,zipfile.ZIP_STORED)):
                    raise ValueError('bad local header')
                start=offset+30+n+x
                payload=remote.buf[start:start+m.compress_size]
                data=zlib.decompress(payload,-15) if m.compress_type else payload
            else:data=path.read_bytes()
            if len(data)!=m.file_size or zlib.crc32(data)!=m.CRC:raise ValueError('bad member CRC')
            with Image.open(BytesIO(data)) as im:
                if im.format!='JPEG' or list(im.size)!=wanted[uid]['size']:raise ValueError(f'wrong dimensions {uid} {im.size}')
                im.verify()
            if not path.exists():
                path.with_suffix('.part').write_bytes(data)
                path.with_suffix('.part').rename(path)
            rows.append(dict(id=uid,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),crc=m.CRC))
        return rows
    rows=[]
    with ThreadPoolExecutor(3) as workers:
        for part in workers.map(one,groups):
            rows.extend(part)
            print(len(rows),len(wanted),flush=True)
    result['files']=rows
    result['acquired']=datetime.now(timezone.utc).isoformat()
    dest=DEST/'pilot.json'
    dest.with_suffix('.tmp').write_text(json.dumps(result,indent=2),encoding='utf8')
    dest.with_suffix('.tmp').replace(dest)


if __name__=='__main__':collect()
