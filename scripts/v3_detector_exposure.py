"""Separate same-source keys from visually similar sea backgrounds. No role inference."""
from collections import Counter, defaultdict
from pathlib import Path
import re
import cv2
import numpy as np
from v3_detector_frames import OUT,V,sha,read,dump


def parse_key(path):
    m=re.search(r'(DJI_0915_\d{4}_\d+m?(?:_\d{1,2})?)[_-](\d{6})(?:_|-|$)',Path(path).stem)
    return (m[1].replace('0007_40m','0007_40'),int(m[2])) if m else None


def compare(a,b,boxes):
    def small(image):
        return cv2.resize(image,(320,180),interpolation=cv2.INTER_AREA)
    def crop(image,xywh):
        x,y,w,h=xywh
        height,width=image.shape[:2]
        cx,cy=x*width,y*height
        size=max(w*width,h*height)*.8
        patch=image[max(int(cy-size),0):int(cy+size+1),max(int(cx-size),0):int(cx+size+1)]
        return cv2.resize(patch,(48,48),interpolation=cv2.INTER_AREA)
    patches=[float(cv2.absdiff(crop(a,q),crop(b,q)).mean()) for q in boxes]
    return dict(scene_mae=float(cv2.absdiff(small(a),small(b)).mean()),target_mae=patches)


def run():
    cv2.setNumThreads(1)
    refs=V/'acquisition/sea_mot/reference.json'
    path=OUT/'similarity.json'
    sim=read(path)
    if sim['reference']!=sha(refs) or sim['manifest']!=sha(OUT/'manifest.json'):
        raise ValueError('changed reference')
    rows=read(OUT/'manifest.json')['rows']
    by_sha={r['image_sha']:r for r in rows}
    originals=defaultdict(list)
    for r in read(refs)['rows']:
        if 'v2_train' in r['roles']:
            key=parse_key(r['path'])
            if key:originals[key].append(r)
    exposures=[]
    def image(h):
        p=OUT/by_sha[h]['image']
        if sha(p)!=h:raise ValueError('changed frame')
        return cv2.imread(str(p))
    def boxes(h):
        row=by_sha[h]
        p=OUT/row['label']
        if sha(p)!=row['label_sha']:raise ValueError('changed target')
        return [list(map(float,s.split()[1:])) for s in p.read_text().splitlines()]
    for r in rows:
        clip,f=r['clip'],r['frame']
        same=[k for k in originals if k[0]==clip]
        if not same:continue
        near=min(same,key=lambda k:abs(k[1]-f))
        exposures.append(dict(image=r['image_sha'],split=r['split'],nearest=near,delta=abs(f-near[1]),
                              matches=[a['sha256'] for a in originals[near]]))
    # Measure all flagged cross-split pairs at held-out target coordinates.
    pairs=[]
    by_val=defaultdict(list)
    for item in sim['pairs']:
        if item['split']=='cross':
            x,y=item['left'],item['right']
            if by_sha[x]['split']=='train':x,y=y,x
            by_val[x].append(y)
    for val,train in by_val.items():
        a=image(val)
        for h in train:
            pairs.append(dict(val=val,train=h,**compare(a,image(h),boxes(val))))
    summary=dict(same_clip=Counter(x['split'] for x in exposures),
                 same_key=Counter(x['split'] for x in exposures if x['delta']==0),
                 v2_names=sum(map(len,originals.values())),cross=len(pairs),
                 identical_target=sum(min(x['target_mae'])==0 for x in pairs),
                 nearest_target=min((min(x['target_mae']) for x in pairs),default=None))
    dump(OUT/'exposure.json',dict(code=sha(__file__),similarity=sha(path),summary=summary,
         exposures=exposures,pairs=pairs,diagnostic_only=True,approved_frames=0,blind=0))
    print(summary)


if __name__=='__main__':
    run()
