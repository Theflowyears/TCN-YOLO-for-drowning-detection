from reset_semantic_candidates import ROOT,read,sha
from pathlib import Path
import json,cv2,numpy as np
base=ROOT/'registry'
out=ROOT/'annotation/reset_strips'
meta,=[r for r in read(ROOT/'acquisition/role9/manifest.json') if r['uid']=='50698758']
p=ROOT.parents[2]/meta['path']
if sha(p)!=meta['sha256'] or meta['blind']:raise ValueError(p)
jobs=[r for r in read(base/'reset_strip_review/review.json')['rows'] if r['action']=='review_N06']
targets={f for r in jobs for f in r['frames']}
if len(targets)!=80:raise ValueError('coverage')
c=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
frames={}
for i in range(max(targets)+1):
    if not c.grab():raise ValueError('short source')
    if i in targets:
        ok,img=c.retrieve()
        if not ok:raise ValueError(i)
        frames[i]=cv2.resize(img,(192,108),interpolation=cv2.INTER_AREA)
c.release()
for r in jobs:
    seq=[frames[f] for f in r['frames']]
    tile=np.vstack([np.hstack(seq[j:j+4]) for j in range(0,16,4)])
    if not cv2.imwrite(str(out/('N06_'+str(r['frames'][0])+'.jpg')),tile):raise ValueError('write')
print(len(frames))
