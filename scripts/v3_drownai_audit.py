"""Check the local DrownAI sample against the bundled example, without fabricating event labels."""
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from run_v3 import O,ROOT,read,sha
from v3_sources import dump


def thumb(im):
    return cv2.resize(im,(64,48),interpolation=cv2.INTER_AREA)


def compare(thumbs,im):
    frame=thumb(im)
    err=np.abs(thumbs.astype(np.int16)-frame).mean((1,2,3))
    first,second=np.argsort(err,kind='stable')[:2]
    return dict(nearest=int(first),mae=float(err[first]),runner_up=float(err[second]),
                identical_thumbnails=int((err==0).sum()))


def audit():
    d=ROOT/'data/external/drownai_author_sample'
    manifest=d/'frames_source.json'
    video=d/'exercise.avi'
    data=read(manifest)
    cap=cv2.VideoCapture(str(video))
    frames=[]
    try:
        expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while True:
            ok,im=cap.read()
            if not ok:break
            frames.append(thumb(im))
    finally:cap.release()
    if len(frames)!=expected or expected<2:raise ValueError('invalid example video')
    thumbs=np.stack(frames)
    records=[]
    for r in data['rows']:
        p=(d/r['file']).resolve()
        if not p.is_relative_to(d.resolve()) or sha(p)!=r['sha256']:raise ValueError('changed author sample')
        im=cv2.imread(str(p))
        if im is None:raise ValueError('unreadable image')
        records.append(dict(**r,width=im.shape[1],height=im.shape[0],**compare(thumbs,im)))
    if not records:raise ValueError('no samples')
    result=dict(repository=data['repository'],source=sha(manifest),video_sha256=sha(video),video_frames=expected,
                samples=len(records),folders=Counter(r['class_folder'] for r in records),
                exact_thumbnail_candidates=sum(r['identical_thumbnails']>0 for r in records),
                min_thumbnail_mae=min(r['mae'] for r in records),code=sha(__file__),
                missing=['person_id','event_interval','verified_image_to_video_map'],
                status='quarantine',supervised=0,blind=0,rows=records)
    dump(O/'reports/drownai_sample.json',result)
    print({k:v for k,v in result.items() if k!='rows'})


if __name__=='__main__':audit()
