"""Metadata-only linkage. Do not fetch video, infer track IDs, or promote reviews to ground truth."""
from collections import Counter,defaultdict
from pathlib import Path
from urllib.parse import parse_qs,urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import csv,hashlib,json,re
from run_v3 import O,read,sha
from v3_lifeguard import BASE,DIGEST
from v3_sources import dump

DIR=O/'acquisition/hydro_knight'
REV='65fb7ae8a1a6a81b194a98b48a3334f6c6cf6a31'
TREE='62a86b9669633683f6d852c876f4128ff92a82961311fedd66f7e8379b946e08'
FILES=['data/manifests/pool_footage.jsonl','data/annotations/label_reviews.json',
       'data/annotations/labeled_by_claude.json','README.md','LICENSE']


def verified_files():
    if sha(DIR/'tree.json')!=TREE or sha(BASE/'source.zip')!=DIGEST:
        raise ValueError('changed archive')
    tree=read(DIR/'tree.json')
    if tree['sha']!=REV or tree['truncated']:raise ValueError('unverified tree')
    blobs={r['path']:r['sha'] for r in tree['tree'] if r['type']=='blob'}
    sources={}
    for name in FILES:
        path=DIR/Path(name).name
        data=path.read_bytes()
        if hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()!=blobs[name]:
            raise ValueError('changed remote metadata')
        sources[name]=sha(path)
    if sources!=read(Path(__file__).with_name('v3_pool_exposure.json'))['blobs']:
        raise ValueError('unexpected blob digest')
    return sources


def youtube(url):
    parts=urlsplit(url)
    if parts.hostname not in ('www.youtube.com','youtube.com','youtu.be'):return None
    ids=([parts.path.strip('/')] if parts.hostname=='youtu.be' else parse_qs(parts.query).get('v',[]))
    if len(ids)!=1 or not re.fullmatch('[a-zA-Z0-9_-]{11}',ids[0]):raise ValueError('bad video ID')
    return ids[0]


def seconds(t):
    h,m,s=t.split(':')
    return int(h)*3600+int(m)*60+float(s)


def catalog():
    # Use the publisher's truncated filename fields only for lookup. Keep fractional times.
    with ZipFile(BASE/'source.zip') as z:
        index={}
        csvfile,=[n for n in z.namelist() if n.endswith('/datalist.csv')]
        for video,a,b,x,y,w,_ in csv.reader(z.read(csvfile).decode().splitlines()):
            timing='--'.join(t[:-3].replace(':','-') for t in (a,b))
            region='--'.join(v[:-2].replace('.','-') for v in (x,y,w))
            key=f'{video}_{timing}_{region}'
            if key in index:raise ValueError('ambiguous snippet')
            index[key]=(video,seconds(a),seconds(b))
        clips=defaultdict(list)
        for name in z.namelist():
            if not name.endswith('.xml'):continue
            video,start,end=index[Path(name).stem]
            frames=ET.fromstring(z.read(name)).findall('image')
            if not frames or any(int(f.attrib['id'])!=k for k,f in enumerate(frames)):
                raise ValueError('incomplete clock')
            occupied=[k for k,f in enumerate(frames) if any(b.attrib['label']=='drown' for b in f.findall('box'))]
            clips[video].append(dict(snippet=Path(name).stem,start=start,end=end,frames=len(frames),
                    first=start+occupied[0]/30 if occupied else None,
                    last=start+occupied[-1]/30 if occupied else None,
                    duration_error=abs((end-start)-len(frames)/30)))
        return clips,{r[0] for r in index.values()}


def compare(event,clip):
    start,end=event['start'],event['end']
    if not 0<=start<end:raise ValueError('bad event interval')
    first=clip['first']
    if clip['duration_error']>.10:return 'clock_discrepancy'
    if clip['end']<=start or end<=clip['start']:return 'disjoint_intervals'
    if first is None:return 'no_drown_box'
    if first==clip['start'] or start<clip['start']:return 'left_censored'
    if abs(first-start)<=1:return 'within_one_second'
    return 'earlier_box' if first<start else 'later_box'


def audit():
    sources=verified_files()
    catalogued,listed=catalog()
    pool=list(map(json.loads,(DIR/'pool_footage.jsonl').read_text(encoding='utf8').splitlines()))
    reviews=read(DIR/'label_reviews.json')
    assisted=read(DIR/'labeled_by_claude.json')
    if set(reviews)!=set(assisted) or len(set(r['clip_id'] for r in pool))!=len(pool):
        raise ValueError('ambiguous review identity')
    rows=[]
    for record in pool:
        uid=record['clip_id']
        video=youtube(record['source_url'])
        events=record['events']
        if len(events)!=int(record['label']=='distress'):raise ValueError('unknown event layout')
        detail=dict(clip=uid,video=video,label=record['label'],assisted=uid in assisted,
                    review=reviews.get(uid,{}).get('verdict'),matches=[])
        if events:
            event,=events
            if record['start_sec']!=0 or event['label']!='distress':raise ValueError('check offset')
            detail.update(points=len(event.get('victim',[])),contact=event.get('contact') is not None)
            for clip in catalogued.get(video,[]):
                detail['matches'].append(dict(snippet=clip['snippet'],status=compare(event,clip),
                    delta=round(clip['first']-event['start'],4) if clip['first'] is not None else None))
        rows.append(detail)
    ids={r['video'] for r in rows if r['video']}
    positives=[r for r in rows if r['label']=='distress']
    counts=dict(records=len(rows),youtube=len(ids),labels=Counter(r['label'] for r in rows),
                positive_ids=len({r['video'] for r in positives}),with_points=sum(bool(r['points']) for r in positives),
                with_contact=sum(r['contact'] for r in positives),assisted=len(assisted),
                verdicts=Counter(x['verdict'] for x in reviews.values()),
                listed_overlap=len(ids&listed),xml_overlap=len(ids&catalogued.keys()),
                matched_distress_ids=len({r['video'] for r in positives if r['matches']}),
                status=Counter(x['status'] for r in rows for x in r['matches']))
    result=dict(counts=counts,sources=sources,revision=REV,code=sha(__file__),archive=DIGEST,
                disposition='metadata_only_no_original_media_rights_no_verified_actor_boxes',
                diagnostic_only=True,approved_frames=0,blind=0,exposed_ids=sorted(ids|listed),rows=rows)
    if result['exposed_ids']!=read(Path(__file__).with_name('v3_pool_exposure.json'))['exposed_ids']:
        raise ValueError('different historical cohort')
    return result


if __name__=='__main__':
    report=audit()
    dump(DIR/'report.json',report)
    print(report['counts'])
