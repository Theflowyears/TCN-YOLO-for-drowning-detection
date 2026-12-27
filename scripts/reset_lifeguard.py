"""Rank unambiguous Lifeguard training annotations for original-source clearance only."""
from zipfile import ZipFile
from xml.etree import ElementTree as ET
from collections import Counter
from pathlib import Path
import json
from v3_lifeguard import BASE,DIGEST,REV,sha

def runs(frames):
    seq=[]
    for i,row in enumerate(frames):
        if int(row.attrib['id'])!=i:raise ValueError('bad frame order')
        boxes=row.findall('box')
        v=None
        if len(boxes)==1:
            box=boxes[0]
            x,y,r,b=[float(box.get(k)) for k in ('xtl','ytl','xbr','ybr')]
            if 0<=x<r<=int(row.get('width')) and 0<=y<b<=int(row.get('height')) and box.get('occluded')=='0':
                v=(i,box.get('label'),(x,y,r,b))
        if v and seq:
            l,t,u,z=seq[-1][2]
            area=max(0,min(u,r)-max(x,l))*max(0,min(z,b)-max(y,t))
            if seq[-1][1]!=v[1] or area<.3*((r-x)*(b-y)+(u-l)*(z-t)-area):
                if len(seq)>=48:yield seq
                seq=[]
        if not v:
            if len(seq)>=48:yield seq
            seq=[]
        else:seq.append(v)
    if len(seq)>=48:yield seq

def main():
    p=BASE/'source.zip'
    if sha(p)!=DIGEST:raise ValueError('archive mismatch')
    pre='drowning-detection-'+REV+'/'
    rows=[]
    with ZipFile(p) as z:
        def partition(name):
            return {r.split(',')[0] for r in z.read(pre+'dataset_utils/splitlists/'+name+'.csv').decode().splitlines()}
        test={k[:11] for k in partition('test')}
        train=partition('train')
        skip=[k for k in train if k[:11] in test]
        for k in sorted(train-set(skip)):
            doc=ET.fromstring(z.read(pre+'dataset_lifeguard/labels/'+k+'.xml'))
            for seq in runs(doc.findall('image')):
                rows.append(dict(source=k[:11],clip=k,label=seq[0][1],first=seq[0][0],last=seq[-1][0],frames=len(seq),training=False,role=None))
    from v3_pool_link import DIR,verified_files,youtube
    verified_files()
    pool=list(map(json.loads,(DIR/'pool_footage.jsonl').read_text(encoding='utf8').splitlines()))
    ids={youtube(r['source_url']) for r in pool}
    for row in rows:
        row['hydro_source_overlap']=row['source'] in ids
    out=BASE.parent/'reset_lifeguard'
    out.mkdir(exist_ok=True)
    (out/'intervals.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    stats=dict(sha256=DIGEST,train_clips=len(train),excluded_overlap=len(skip),runs=Counter(x['label'] for x in rows),
               distinct_source_ids={k:len({x['source'] for x in rows if x['label']==k}) for k in ('drown','swim')},
               hydro_shared_ids=len({r['source'] for r in rows if r['hydro_source_overlap']}),all_ids=len({r['source'] for r in rows}),approved=0,note='Annotation only. Single visible box continuity is not identity. Rights, original video, timing, scene and role verification pending.')
    (out/'summary.json').write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=='__main__':main()
