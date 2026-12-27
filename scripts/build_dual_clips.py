"""Rebuild paired descriptors from raw tracked originals. Per-track anchors use seconds + xyxy."""
import argparse
from collections import deque
from pathlib import Path
import cv2
import torch
import numpy as np
from prepare_dual import sha, read, components
from scripts.build_training_index import examples, sequences, to_windows
from scripts.train_video_clip_head import load_blocked_groups
from drone_rescue.temporal.video_clip import Swin3DMultiScaleEncoder,crop_square_rgb


def encode(rows,device):
    encoder=Swin3DMultiScaleEncoder().to(device).eval()
    features=[]
    records=[]
    motion=[]
    for track in rows:
        path=Path(track['path'])
        if track['split']!='train' or track['label'] not in (0,1) or track.get('auto_proposal'):
            raise ValueError('expected manual train tracks')
        if sha(path)!=track['source_sha256']:
            raise ValueError('changed video')
        cap=cv2.VideoCapture(str(path))
        try:
            for seq in sequences(examples(path,track['anchors'],10)):
                by_frame={}
                for desc,observations in to_windows(seq,16):
                    if len(observations)!=16:
                        continue
                    crops=[]
                    for idx,t,box,*_ in observations:
                        if idx not in by_frame:
                            if not cap.set(cv2.CAP_PROP_POS_FRAMES,idx):
                                raise ValueError('seek failed')
                            ok,frame=cap.read()
                            if not ok:
                                raise ValueError('decode failed')
                            by_frame[idx]=[crop_square_rgb(frame,box,scale=s,out_size=n)
                                           for s,n in [(2.2,160),(1.65,112),(2.2,112)]]
                        crops.append(by_frame[idx])
                    imgs=[[np.stack(a)] for a in zip(*crops)]
                    features.append(encoder.encode_batch(*imgs,device)[0].cpu())
                    motion.append(desc)
                    records.append(dict(group=track['canonical_group'],sha256=track['source_sha256'],
                        track=track['track_id'],frames=[r[0] for r in observations],view=track['view'],
                        label=track['label'],role=track['role'],reviewed=track.get('reviewed',False)))
                    by_frame={i:c for i,c in by_frame.items() if i>=observations[0][0]}
        finally:
            cap.release()
    if not features:
        raise ValueError('no complete windows')
    x=torch.stack(features)
    return dict(X_sw22=x[:,:768],X_sw16=x[:,768:1536],X_r222=x[:,1536:],motion=torch.stack(motion),
                g=[r['group'] for r in records],y=[r['label'] for r in records],v=[r['view'] for r in records],
                r=[r['role'] for r in records],records=records,diagnostic_only=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tracks',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    rows=components(read(args.tracks))
    from prepare_dual import canonical
    if {r['canonical_group'] for r in rows}&set(map(canonical,load_blocked_groups())):
        p.error('held-out sources')
    result=encode(rows,torch.device(args.device))
    result['source_manifest_sha256']=sha(args.tracks)
    with args.out.open('xb') as f:
        torch.save(result,f)
