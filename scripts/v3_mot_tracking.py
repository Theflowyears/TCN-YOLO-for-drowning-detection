"""Use the same tiled detections for each tracker. No behavior or split claims."""
import json,math,zipfile,zlib,time
from collections import Counter
from datetime import datetime
import torch
import cv2
from v3_mot_pilot import annotations,plan,Remote,DEST,TAIL,PIN
from v3_track_eval import Metrics,summary,tracking_targets,V3TrackManager,Detection
from drone_rescue.inference.joint import predict_tiled,predict_detections
from run_v3 import ROOT,O,CFG,read,sha
from v3_sources import dump

OUT=O/'tracking/sea_mot'


def stamps(clip):
    times=[datetime.fromisoformat(f['stamp']) for f in clip['frames']]
    return [(t-times[0]).total_seconds() for t in times]


def load_image(path,frame):
    im=cv2.imread(str(path))
    if im is None or list(im.shape[1::-1])!=frame['size']:raise ValueError('wrong image shape')
    return im


def detect(model,frames,device):
    def views(images):
        return predict_detections(model,images,confidence=.06,imgsz=640,device=device)
    result=[]
    for f in frames:
        im=load_image(DEST/'frames'/f"{f['id']}.jpg",f)
        boxes=predict_tiled(views,[im],grid=2)[0]
        dets=[]
        for d in boxes:
            if not all(map(math.isfinite,d.bbox)):raise ValueError('invalid detection')
            b=[min(1.,max(0.,x)) for x in d.bbox]
            if b[0]<b[2] and b[1]<b[3]:
                dets.append(dict(box=b,c=d.confidence,cls=d.class_id))
        result.append(dict(id=f['id'],detections=dets))
    return result


def evaluate(clip,rows):
    t=stamps(clip)
    fps=(len(t)-1)/t[-1]
    trackers={k:V3TrackManager(fps,k,min_hits=1,max_area_ratio=3.) for k in ('K0','K5')}
    stats={k:Metrics() for k in trackers}
    for i,(f,row) in enumerate(zip(clip['frames'][::3],rows,strict=True)):
        if row['id']!=f['id']:raise ValueError('order changed')
        frame=load_image(DEST/'frames'/f"{f['id']}.jpg",f)
        det=[Detection(d['cls'],tuple(d['box']),d['c']) for d in row['detections']]
        strong=[d for d in det if d.confidence>=.18]
        weak=tuple(d for d in det if .06<=d.confidence<.18)
        for name,tracker in trackers.items():
            index=i*3
            tracks=tracker.update(strong,index,low_confidence=weak,frame=frame,timestamp=t[index])
            stats[name].update([dict(id=k,box=b) for k,b in f['people'].items()],
                               [tr for tr in tracks if tr.last_index==index])
            stats[name].c['camera']+=int(tracker.camera['applied'])
            stats[name].c['duplicates']+=tracker.duplicates
            stats[name].c['deferred']+=len(tracker.unassigned_boxes)
            tracker.clear_finished()
    return {name:dict(m.counts()) for name,m in stats.items()}


def run(follow=False):
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if sha(DEST/'central.bin')!=TAIL:raise ValueError('directory mismatch')
    with zipfile.ZipFile(Remote()) as z:
        members={int(p.filename.split('/')[-1][:-4]):p for p in z.filelist
                 if p.filename.startswith('Compressed/train/') and p.filename.endswith('.jpg')}
    pilot=plan(annotations())
    cfg=read(CFG)
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    models={}
    code=[sha(p) for p in [__file__,'scripts/v3_mot_pilot.py','scripts/v3_track_eval.py',
             'src/drone_rescue/inference/joint.py','src/drone_rescue/tracking/v3.py']]
    OUT.mkdir(exist_ok=True,parents=True)
    done={}
    deadline=time.monotonic()+3600
    while True:
        for clip in pilot['clips']:
            vid=clip['video']
            if vid in done:continue
            paths={r['id']:DEST/'frames'/f"{r['id']}.jpg" for r in clip['frames']}
            if not all(p.exists() for p in paths.values()):continue
            files={}
            for i,p in paths.items():
                data=p.read_bytes()
                if len(data)!=members[i].file_size or zlib.crc32(data)!=members[i].CRC:
                    raise ValueError('corrupt frame')
                files[str(i)]=sha(p)
            result={}
            for branch in ('motion','semantic'):
                weight=cfg[branch]['detector']
                key=dict(source=PIN,detector=weight['sha256'],device=device,code=code,files=files)
                path=OUT/f'{vid}_{branch}.json'
                if not path.exists():
                    if branch not in models:
                        if sha(weight['path'])!=weight['sha256']:raise ValueError('weight changed')
                        models[branch]=YOLO(weight['path'])
                        print(branch,models[branch].names,flush=True)
                    rows=detect(models[branch],clip['frames'][::3],device)
                    counts=evaluate(clip,rows)
                    dump(path,dict(key=key,rows=rows,counts=counts))
                saved=read(path)
                if saved['key']!=key:raise ValueError('changed MOT inputs')
                result[branch]=dict(digest=sha(path),counts=saved['counts'])
                print(vid,branch,[summary(Counter(c))['idf1'] for c in saved['counts'].values()],flush=True)
            done[vid]=dict(day=clip['day'],arms=result)
            totals={}
            for branch in result:
                scores={k:summary(sum((Counter(r['arms'][branch]['counts'][k]) for r in done.values()),Counter()))
                        for k in ('K0','K5')}
                totals[branch]=dict(scores=scores,targets=tracking_targets(scores))
            report=dict(diagnostic_only=True,approved_frames=0,blind=0,expected=len(pilot['clips']),
                        evaluated=len(done),days=len({r['day'] for r in done.values()}),source=PIN,
                        clips=done,totals=totals,limitation='Train-only, short segments, unknown detector exposure and role.')
            dump(OUT/'progress.json',report)
        if len(done)==len(pilot['clips']) and (DEST/'pilot.json').exists():
            manifest=read(DEST/'pilot.json')
            if manifest['annotation_sha256']!=PIN:raise ValueError('manifest mismatch')
            report['manifest']=sha(DEST/'pilot.json')
            dump(OUT/'report.json',report)
            return
        if not follow:return
        if time.monotonic()>deadline:raise TimeoutError('incomplete MOT pilot')
        time.sleep(10)


if __name__=='__main__':
    import sys
    run('--follow' in sys.argv)
