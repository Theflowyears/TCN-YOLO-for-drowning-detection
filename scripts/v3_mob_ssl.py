"""Non-overlapping MOBDrone SSL candidates, publisher training split only, CPU, one source group."""
import hashlib,json,math,sys
from collections import defaultdict, Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import torch
from v3_pair import features,motion_patch,sha,read,canonical,MOTION_PROFILE
from historical_holdouts import protection

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data/external/mobdrone_video_expanded'
V=ROOT/'outputs/experiments/dual_v3'
OUT=V/'pretraining/mob'
GROUP='mobdrone:official_training'


def person_boxes(items,w,h):
    """Drop ambiguous repeated IDs and occluded boxes even when one valid box exists."""
    counts=Counter(x.get('attributes',{}).get('track_id') for x in items)
    valid={}
    for x in items:
        attr=x.get('attributes',{})
        key=attr.get('track_id')
        if type(key)!=int or key<0 or counts[key]!=1 or attr.get('occluded') or x.get('iscrowd'):
            continue
        l,t,bw,bh=x['bbox']
        if not all(map(math.isfinite,(l,t,bw,bh))):
            continue
        box=max(l/w,0),max(t/h,0),min((l+bw)/w,1),min((t+bh)/h,1)
        if box[0]<box[2] and box[1]<box[3]:
            valid[key]=box
    return valid


def schedule(frames,fps,excluded):
    """Reset even for unsampled annotation gaps. Allocate a source frame to one track only."""
    if not 10<=fps<=240:
        raise ValueError('unsupported FPS')
    seq=defaultdict(list)
    j=0
    for f,boxes in enumerate(frames):
        if any(a-.5*fps<=f<b+.5*fps for a,b in excluded):
            boxes={}
        for k in list(seq):
            if k not in boxes:
                del seq[k]
        if f!=round(j*fps/10):
            continue
        j+=1
        # Prefer the longest ongoing identity, then the lowest publisher ID.
        for k in sorted(boxes,key=lambda t:(-len(seq.get(t,[])),t)):
            seq[k].append((f,boxes[k]))
            if len(seq[k])==16:
                yield k,seq[k]
                seq.clear()
                break


def process(args):
    path,member,rows,exclude,key=args
    h=member['sha256']
    if path.stat().st_size!=member['bytes'] or sha(path)!=h:
        raise ValueError('source mismatch '+path.name)
    output=OUT/(path.stem+'.pt')
    if output.exists():
        saved=torch.load(output,map_location='cpu',weights_only=True)
        if saved['key']!=key:
            raise ValueError('stale extraction '+path.name)
        return saved
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    windows=[]
    try:
        fps=cap.get(5)
        w,hgt=int(cap.get(3)),int(cap.get(4))
        if not cap.isOpened() or any((a,b)!=(w,hgt) for a,b,_ in rows):
            raise ValueError('source geometry mismatch '+path.name)
        planned=list(schedule([p[2] for p in rows],fps,exclude))
        tasks={f:b for _,group in planned for f,b in group}
        patches={}
        for f in range(len(rows)):
            if not cap.grab():
                raise ValueError('truncated recording '+path.name)
            if f not in tasks:
                continue
            ok,pixels=cap.retrieve()
            if not ok:raise ValueError('unreadable frame')
            patches[f]=motion_patch(pixels,tasks[f])
        for track,group in planned:
            if any(patches[f] is None for f,b in group):
                continue
            x,mask=features([(f/fps,b,patches[f]) for f,b in group])
            if not mask.all() or x.shape!=(16,32) or not torch.isfinite(x).all():
                raise ValueError('invalid features')
            windows.append(dict(track=track,frames=[f for f,b in group],boxes=[b for f,b in group],
                                view='aerial',x=x))
    finally:
        cap.release()
    result=dict(key=key,group=GROUP,sha256=h,source='https://zenodo.org/records/5996890',
                fps=fps,clip=path.stem,excluded=exclude,windows=windows,diagnostic_only=True,
                feature_profile=MOTION_PROFILE)
    tmp=output.with_suffix('.tmp')
    torch.save(result,tmp)
    tmp.replace(output)
    print(path.stem,len(windows),flush=True)
    return result


def inventory():
    source=read(D/'source.json')
    if (source['doi']!='10.5281/zenodo.5996890' or source['license']!='cc-by-4.0'
            or source['selection']!='all official train clips; localization labels only'):
        raise ValueError('publisher metadata changed')
    file=D/'annotations_person_coco_classes.json'
    with file.open('rb') as f:
        if source['annotation_md5']!='md5:'+hashlib.file_digest(f,'md5').hexdigest():
            raise ValueError('annotation integrity')
    ann=read(file)
    person,=[r['id'] for r in ann['categories'] if r['name']=='person']
    objects=defaultdict(list)
    for r in ann['annotations']:
        if r['category_id']==person:objects[r['image_id']].append(r)
    clips=defaultdict(dict)
    for r in ann['images']:
        name,i=Path(r['file_name']).stem.rsplit('_',1)
        if not name.startswith('DJI_0915_'):
            continue
        if name=='DJI_0915_0007_40m':
            name='DJI_0915_0007_40'
        if int(i) in clips[name]:
            raise ValueError('duplicate source frame')
        w,h=r['width'],r['height']
        clips[name][int(i)]=(w,h,person_boxes(objects[r['id']],w,h))
    members=source['members']
    if (len(clips)!=40 or len(members)!=40 or {Path(x['member']).stem for x in members}!=set(clips)
            or len({x['sha256'] for x in members})!=40):
        raise ValueError('unexpected source inventory')
    blocked=protection(ROOT/'outputs/joint')
    if blocked['missing']:raise ValueError('incomplete history')
    banned=blocked['blocked']
    if canonical(GROUP) in {canonical(g) for g in banned['group']}:
        raise ValueError('historical recording group')
    excluded=defaultdict(list)
    for r in map(json.loads,(V/'registry/tracks.jsonl').read_text().splitlines()):
        excluded[r['source_sha256']].append((r['first'],r['stop']))
    for r in map(json.loads,(V/'registry/current_events.jsonl').read_text().splitlines()):
        excluded[r['source_sha256']].append((r['start'],r['stop']))
    for m in members:
        stem=Path(m['member']).stem
        if m['sha256'] in banned['hash'] or stem.lower() in banned['video']:
            raise ValueError('holdout conflict '+stem)
    dependency=[sha(p) for p in [Path(__file__),Path(__file__).with_name('v3_pair.py'),
                ROOT/'src/drone_rescue/temporal/motion.py',ROOT/'src/drone_rescue/temporal/kinematics.py']]
    for m in members:
        h=m['sha256']
        stem=Path(m['member']).stem
        grid=clips.pop(stem)
        if set(grid)!=set(range(len(grid))):
            raise ValueError('annotation clock gap')
        key=(h,source['annotation_md5'],dependency,excluded[h])
        yield D/(stem+'.mp4'),m,[grid[i] for i in range(len(grid))],excluded[h],key


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with ThreadPoolExecutor(3) as workers:
        rows=list(workers.map(process,inventory()))
    index=[]
    seen=set()
    for row in rows:
        for w in row['windows']:
            if any((row['sha256'],f) in seen for f in w['frames']):
                raise ValueError('repeated frame')
            seen.update((row['sha256'],f) for f in w['frames'])
            index.append(dict(sha256=row['sha256'],clip=row['clip'],group=GROUP,
                              **{k:v for k,v in w.items() if k!='x'}))
    report=dict(diagnostic_only=True,approved_for_quota=0,clips=len(rows),unique_raw_frames=len(seen),
        windows=len(index),groups={GROUP:len(index)},hz=10,length=16,dimensions=32,
        view='aerial',license='CC BY 4.0',doi='10.5281/zenodo.5996890',excluded_intervals=sum(len(r['excluded']) for r in rows),
        excluded_margin_seconds=.5,blocked='One source group only. Not eligible for standalone training or independent validation. Historical training material, not new acquisitions.',
        files={r['clip']:sha(OUT/(r['clip']+'.pt')) for r in rows})
    (OUT/'candidate_windows.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in index))
    (OUT/'candidate_report.json').write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k!='files'})

if __name__=='__main__':
    main()
