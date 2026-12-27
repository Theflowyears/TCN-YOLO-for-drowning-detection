"""Train-only MOBDrone pilot. Block related file suffixes, retain publisher keyframes only."""
from collections import defaultdict
from pathlib import Path
import cv2
import shutil
from v3_mob_detect import plans, images, V, read, sha, dump
from v3_mob_ssl import D, GROUP

OUT=V/'detector/mob_keyframes'
ANN=D/'annotations_person_coco_classes.json'


def recording(stem):
    prefix,date,n,*rest=stem.split('_')
    if prefix!='DJI' or date!='0915' or len(n)!=4 or not n.isdigit():
        raise ValueError('unrecognized source')
    return int(n)


def keyframes(ann):
    names={i['id']:Path(i['file_name']).stem.rsplit('_',1) for i in ann['images']
           if i['file_name'].startswith('DJI_0915_')}
    person,=[i['id'] for i in ann['categories'] if i['name']=='person']
    groups=defaultdict(list)
    for a in ann['annotations']:
        if a['category_id']==person and a['image_id'] in names:
            groups[a['image_id']].append(a)
    result=defaultdict(dict)
    for i,items in groups.items():
        if not all(a['attributes'].get('keyframe') is True and not a['attributes'].get('occluded')
                   and not a.get('iscrowd') for a in items):continue
        name,f=names[i]
        if name=='DJI_0915_0007_40m':name='DJI_0915_0007_40'
        result[name][int(f)]=len(items)
    return result


def pick(candidates,allocated,rows):
    ids=sorted(f for f,n in candidates.items() if f not in allocated and n==len(rows[f][2]) and n>0)
    if len(ids)<=4:return ids
    return [ids[(2*i+1)*len(ids)//8] for i in range(4)]


def labels(boxes):
    lines=[]
    for _,(l,t,r,b) in sorted(boxes.items()):
        if not 0<=l<r<=1 or not 0<=t<b<=1:raise ValueError('bad box')
        lines.append(f'0 {(l+r)/2:.9f} {(t+b)/2:.9f} {r-l:.9f} {b-t:.9f}')
    if not lines:raise ValueError('no label')
    return '\n'.join(lines)+'\n'


def validate(rows):
    seen=set()
    assigned={}
    for r in rows:
        rec=recording(r['clip'])
        split='val' if rec%5==0 else 'train'
        if split!=r['split'] or assigned.setdefault(r['source'],split)!=split:
            raise ValueError('recording split conflict')
        for key in [r['image_sha'],(r['source'],r['frame'])]:
            if key in seen:raise ValueError('duplicate frame')
            seen.add(key)
        for k in ('image','label'):
            if sha(OUT/r[k])!=r[k+'_sha']:raise ValueError('staged input changed')
    if set(assigned.values())!={'train','val'}:raise ValueError('incomplete dataset')


def prepare():
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(OUT).free<27<<30:raise ValueError('disk reserve')
    manifest=OUT/'manifest.json'
    deps=[ANN,D/'source.json',Path(__file__),Path('scripts/v3_mob_detect.py'),Path('scripts/v3_mob_ssl.py'),
          V/'registry/tracks.jsonl',V/'registry/current_events.jsonl',V/'pretraining/mob/candidate_report.json']
    key=[sha(p) for p in deps]
    if manifest.exists():
        saved=read(manifest)
        if saved['key']!=key:raise ValueError('changed dataset')
        validate(saved['rows'])
        return saved
    candidates=keyframes(read(ANN))
    result=[]
    for path,pack,rows,allocated,_ in plans():
        clip=path.stem
        split='val' if recording(clip)%5==0 else 'train'
        # All eligible frames must also fall within a continuous, non-quarantined track window.
        ranges=[(w['frames'][0],w['frames'][-1]) for w in pack['windows']]
        valid={f:n for f,n in candidates[clip].items() if any(a<=f<=b for a,b in ranges)}
        selected=pick(valid,allocated,rows)
        for f,t,image in images(path,pack,rows,selected):
            stem=f'{clip}_{f:06d}'
            im=Path('images')/split/(stem+'.png')
            lb=Path('labels')/split/(stem+'.txt')
            for p in (im,lb):(OUT/p).parent.mkdir(exist_ok=True,parents=True)
            if not cv2.imwrite(str(OUT/im),image,[cv2.IMWRITE_PNG_COMPRESSION,1]):raise OSError('write image')
            (OUT/lb).write_text(labels(rows[f][2]),encoding='utf8')
            result.append(dict(source=pack['sha256'],clip=clip,frame=f,seconds=t,split=split,
                image=im.as_posix(),image_sha=sha(OUT/im),label=lb.as_posix(),label_sha=sha(OUT/lb),
                tracks=sorted(rows[f][2])))
        print(clip,len(selected),flush=True)
    validate(result)
    saved=dict(key=key,group=GROUP,diagnostic_only=True,approved_frames=0,blind=0,rows=result,
               counts={s:sum(r['split']==s for r in result) for s in ('train','val')})
    dump(manifest,saved)
    return saved


if __name__=='__main__':
    print(prepare()['counts'])
