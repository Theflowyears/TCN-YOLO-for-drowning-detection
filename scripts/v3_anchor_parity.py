"""Independently reconstruct anchored crops and both motion heads from frozen detections."""
from collections import defaultdict
from itertools import groupby
import cv2
import torch
from v3_pair import motion_descriptor, motion_patch, kinematic_features
from v3_motion_order import heads, load_tcn_checkpoint, read, replay, sha, dump, O


def reconstruct(row):
    if sha(row['video']) != row['video_sha256']:
        raise ValueError('recording changed')
    cap = cv2.VideoCapture(row['video'])
    frames = {r['frame']: r['tracks'] for r in row['tracking']}
    slots, last = {}, {}
    tracks = defaultdict(list)
    scale = 30 / row['fps']
    try:
        if abs(cap.get(5)-row['fps']) > 1e-6:
            raise ValueError('fps mismatch')
        if row['start_frame'] and not cap.set(1, row['start_frame']):
            raise ValueError('seek')
        for f in range(row['frame_count']):
            if not cap.grab():
                raise ValueError('truncated recording')
            if f not in frames:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError('decode')
            slots[f] = len(slots)
            last = {k:v for k,v in last.items() if (f-v[0])*scale <= 12+1e-8}
            for item in frames[f]:
                tid, box = item['track'], item['box']
                patch = motion_patch(image, box)
                if patch is None:
                    continue
                if tracks[tid] and tid not in last:
                    raise ValueError('identity reused across gap')
                previous, gap = None, 3.
                if tid in last:
                    index, prev = last[tid]
                    previous, gap = motion_patch(prev, box), (f-index)*scale
                tracks[tid].append((f, box, motion_descriptor(patch, previous, gap)))
                last[tid] = f, image
    finally:
        cap.release()
    seq = {}
    for tid, rows in tracks.items():
        indices, boxes, flow = zip(*rows)
        kin = kinematic_features(boxes, [i*scale for i in indices])
        first = slots[indices[0]]
        x = torch.zeros(slots[indices[-1]]-first+1, 32)
        mask = torch.zeros(len(x), dtype=torch.bool)
        pos = [slots[i]-first for i in indices]
        x[pos,:24] = torch.stack([torch.as_tensor(v) for v in flow])
        x[pos,24:] = torch.as_tensor(kin,dtype=x.dtype)
        mask[pos] = True
        seq[tid] = first,x,mask
    for e in row['evidence']:
        first,x,m = seq[e['track']]
        end = slots[e['frame']]-first+1
        start = max(0,end-16)
        mask = m[start:end]
        if end>len(m) or not mask[-1] or int(mask.sum()) != e['valid_steps']:
            raise ValueError('clock mismatch')
        yield torch.nn.functional.pad(x[start:end],(0,0,0,16-len(mask))), torch.nn.functional.pad(mask,(0,16-len(mask)))


def main():
    cv2.setNumThreads(1)
    report = O/'evaluation/F3_anchor/report.json'
    src = O/'tracking/F3_anchor/motion.json'
    reg = read(report)
    if reg['checksum'] != sha(src):
        raise ValueError('stale regression')
    cfg = reg['cfg']
    data = read(src)
    replay(cfg,dict(motion=data))
    inputs, evidence, batches = [], [], []
    for i,row in enumerate(data['rows']):
        inputs.extend(reconstruct(row))
        evidence.extend(row['evidence'])
        batches.extend(len(list(g)) for _,g in groupby(row['evidence'],key=lambda e:e['frame']))
        print(i,len(inputs),flush=True)
    x,m = map(torch.stack,zip(*inputs))
    device = data['device']
    result = dict(diagnostic_only=True, clips=len(data['rows']), observations=len(inputs),
                  code=sha(__file__), report=sha(report), input=sha(src), errors={})
    for key,name in [('temporal','surface'),('aerial','aerial')]:
        ref = cfg['motion'][key]
        if sha(ref['path']) != ref['sha256']:
            raise ValueError('changed weights')
        model,meta = load_tcn_checkpoint(ref['path'],device)
        pred = torch.cat([heads(model,meta['temperature'],a,b) for a,b in
                          zip(x.to(device).split(batches),m.to(device).split(batches),strict=True)]).cpu()
        delta = (pred-torch.tensor([e[name] for e in evidence])).abs()
        result['errors'][name] = delta.amax(0).tolist()
        if not torch.all(delta<=1e-4):
            raise ValueError(result)
    dump(O/'reports/anchor_parity.json',result)
    print(result)


if __name__=='__main__':
    main()
