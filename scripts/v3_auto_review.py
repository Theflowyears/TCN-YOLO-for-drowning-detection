"""Automatic auxiliary screening. No edits to manual votes, historical splits or blind truth."""
from collections import defaultdict,Counter
from pathlib import Path
import sys,json
import cv2
import numpy as np
from PIL import Image,ImageOps
from v3_teacher import OUT,REV,fetch
from v3_split import protected,canonical,sha,read
from drone_rescue.tracking.geometry import iou

R=OUT.parents[1]/'registry'
WEIGHT=Path('../drone-rescue-detection/weights/pretrained/yolo11s.pt')
PROMPTS=['a person struggling to stay above water and drowning',
         'an unconscious person floating face down in water',
         'a person swimming normally in water',
         'a lifeguard helping another swimmer in water',
         'a person resting or treading water calmly',
         'a person on a rescue boat',
         'water with waves and no person']

def rows(name):
    return list(map(json.loads,(R/(name+'.jsonl')).read_text(encoding='utf8').splitlines()))


def prepare():
    groups,hashes,ids=protected()
    sources={s['sha']:s for s in rows('sources')}
    traces={t['track']:t for t in rows('identity_trace')}
    frames=defaultdict(list)
    for f in rows('frames'):frames[f['track']].append((f['frame'],json.loads(f['box'])))
    excluded={}
    jobs=defaultdict(lambda:defaultdict(list))
    for t,r in traces.items():
        h=r['source_sha256']
        src=sources[h]
        if canonical(src['group_id']) in groups or h in hashes or Path(src['path']).stem.casefold() in ids:
            excluded[t]='reserved_source'
        elif not r['license_hint'] or r['sidecar_mismatch']:
            excluded[t]='unresolved_origin'
        elif r['sidecar'] and sha(r['sidecar'])!=r['sidecar_sha256']:
            raise ValueError('changed rights metadata')
        else:
            seq=sorted(frames[t])
            for i in np.linspace(0,len(seq)-1,min(5,len(seq)),dtype=int):
                f,b=seq[i]
                jobs[h][f].append((t,b))
    return sources,jobs,excluded


def crop(image,box):
    h,w=image.shape[:2]
    a,b,c,d=box
    side=max(48,1.8*max((c-a)*w,(d-b)*h))
    x,y=(a+c)*w/2,(b+d)*h/2
    l,t,r,v=max(0,int(x-side/2)),max(0,int(y-side/2)),min(w,int(x+side/2)),min(h,int(y+side/2))
    target=[(a*w-l)/(r-l),(b*h-t)/(v-t),(c*w-l)/(r-l),(d*h-t)/(v-t)]
    return image[t:v,l:r],target


def extract():
    from ultralytics import YOLO
    sources,jobs,excluded=prepare()
    if sha(WEIGHT)!=read('configs/dual_v3.json')['motion']['review']['sha256']:raise ValueError('unverified detector')
    model=YOLO(str(WEIGHT))
    folder=OUT/'crops'
    folder.mkdir(exist_ok=True,parents=True)
    result=[]
    for h,seq in jobs.items():
        p=Path(sources[h]['path'])
        if sha(p)!=h:raise ValueError('source changed')
        cap=cv2.VideoCapture(str(p))
        batch=[]
        def flush():
            if not batch:return
            predictions=model.predict([x[0] for x in batch],imgsz=384,device='cuda:0',conf=.15,classes=[0],verbose=False)
            for (im,t,f,target),pred in zip(batch,predictions,strict=True):
                matches=sorted([iou(target,b) for b in pred.boxes.xyxyn.tolist()],reverse=True)
                name=f'{t}_{f}.png'
                if not cv2.imwrite(str(folder/name),im):raise ValueError('crop failed')
                result.append(dict(track=t,source_sha256=h,frame=f,file=name,sha256=sha(folder/name),
                                   overlap=matches[0] if matches else 0.,competing=sum(m>=.30 for m in matches)))
            batch.clear()
        try:
            last=-1
            for f,targets in sorted(seq.items()):
                if last<0 or f-last>60:
                    if not cap.set(1,f):raise ValueError('seek failed')
                else:
                    for _ in range(last+1,f):
                        if not cap.grab():raise ValueError('gap decode failed')
                ok,image=cap.read()
                if not ok or abs(cap.get(1)-f-1)>.5:raise ValueError('frame mismatch')
                last=f
                for t,b in targets:
                    im,target=crop(image,b)
                    batch.append((im,t,f,target))
                    if len(batch)>=8:flush()
            flush()
        finally:cap.release()
        print(p.name,len(result),flush=True)
    (OUT/'people.json').write_text(json.dumps(dict(excluded=excluded,observations=result,weights=sha(WEIGHT))))


def verdict(track,obs,conflict):
    if conflict:return 'identity_conflict'
    good=[x for x in obs if x['competing']==1]
    if len(good)<3:return 'weak_person_evidence'
    if any(x['competing']>1 for x in obs):return 'competing_people'
    if track['proposed_role'] not in ('auto_drill_active','control_swim','control_rescuer'):
        return 'unspecified_behavior'
    expected={'auto_drill_active':{0,1},'control_swim':{2,4},'control_rescuer':{3}}[track['proposed_role']]
    votes=[x['choice'] for x in good]
    if any(i in ({2,3,4,5} if 0 in expected else {0,1}) for i in votes):return 'role_conflict'
    if sum(i in expected for i in votes)<3:return 'weak_role_evidence'
    return 'weak_positive' if 0 in expected else 'weak_negative'


def automatic_frames(view):
    evidence=read(OUT/'automatic.json')
    if (evidence['teacher']!=REV or evidence['registry_sha256']!=sha(R/'registry.sqlite')
        or evidence['inputs_sha256']!=sha(OUT/'people.json') or evidence['detector']!=sha(WEIGHT)
        or evidence['prompts']!=PROMPTS):
        raise ValueError('stale automatic review')
    sources,jobs,excluded=prepare()
    tracks={r['id']:r for r in rows('tracks')}
    conflicts={k for r in rows('identity_overlap') if r['overlap_frames'] for k in r['tracks']}
    approved={}
    frames=defaultdict(list)
    for f in rows('frames'):frames[f['track']].append(f)
    groups=set()
    labels=Counter()
    for r in evidence['rows']:
        k=r['track']
        t=tracks[k]
        if t['view']!=view or k in excluded or t['status']!='pending_review':continue
        state=verdict(t,r['observations'],k in conflicts)
        if state not in ('weak_positive','weak_negative'):continue
        h=t['source_sha256']
        src=sources[h]
        if h!=r['source_sha256'] or sha(src['path'])!=h:raise ValueError('source mismatch')
        g=canonical(src['group_id'])
        label=int(state=='weak_positive')
        groups.add(g)
        labels[label]+=1
        expected={0,1} if label else {3} if t['proposed_role']=='control_rescuer' else {2,4}
        supported={x['frame'] for x in r['observations'] if x['competing']==1 and x['choice'] in expected}
        for f in frames[k]:
            approved[h,k,f['frame']]=dict(group=g,view=view,person=k,box=json.loads(f['box']),
                label=label if f['frame'] in supported else -100)
    if not all(labels[i] for i in (0,1)) or len(groups)<7:
        raise ValueError(f'{view} automatic review: {labels[1]} positive, {labels[0]} negative tracks, '
                         f'{len(groups)} groups. Need both classes and 7 groups.')
    return approved


def assess():
    fetch()
    sys.path.insert(0,str(OUT/'lib'))
    from tokenizers import Tokenizer
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    def model(name):
        return ort.InferenceSession(str(OUT/(name+'_model_quantized.onnx')),sess_options=opts,providers=['CPUExecutionProvider'])
    def norm(x):
        return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
    text=model('text')
    vision=model('vision')
    tokenizer=Tokenizer.from_file(str(OUT/'tokenizer.json'))
    tokenizer.enable_padding(pad_id=49407,pad_token='<|endoftext|>')
    tokens=tokenizer.encode_batch(PROMPTS)
    arrays=dict(input_ids=np.array([x.ids for x in tokens],dtype=np.int64),
                attention_mask=np.array([x.attention_mask for x in tokens],dtype=np.int64))
    emb=norm(text.run(None,{i.name:arrays[i.name] for i in text.get_inputs()})[0])
    prep=read(OUT/'preprocessor_config.json')
    def image(x):
        p=OUT/'crops'/x['file']
        if sha(p)!=x['sha256']:raise ValueError('crop changed')
        with Image.open(p) as im:
            im=ImageOps.fit(im.convert('RGB'),(224,224),method=Image.Resampling.BICUBIC)
            return ((np.asarray(im)/255.-prep['image_mean'])/prep['image_std']).transpose(2,0,1)
    people=read(OUT/'people.json')
    if people['weights']!=sha(WEIGHT):raise ValueError('changed detector')
    sources,jobs,excluded=prepare()
    if excluded!=people['excluded']:raise ValueError('source protection changed')
    planned=Counter((h,f,t) for h,seq in jobs.items() for f,targets in seq.items() for t,_ in targets)
    obs=people['observations']
    if planned!=Counter((x['source_sha256'],x['frame'],x['track']) for x in obs):
        raise ValueError('incomplete frame evidence')
    by_track=defaultdict(list)
    for i in range(0,len(obs),8):
        batch=obs[i:i+8]
        inputs=np.array([image(x) for x in batch],dtype=np.float32)
        sims=norm(vision.run(None,dict(pixel_values=inputs))[0])@emb.T
        if not np.isfinite(sims).all():raise ValueError('invalid teacher output')
        for x,s in zip(batch,sims,strict=True):
            x.update(similarity=s.tolist(),choice=int(np.argmax(s)))
            by_track[x['track']].append(x)
        if i%200==0:print(i,flush=True)
    conflict={tid for r in rows('identity_overlap') if r['overlap_frames'] for tid in r['tracks']}
    result=[]
    for t in rows('tracks'):
        k=t['id']
        items=by_track[k]
        if any(x['source_sha256']!=t['source_sha256'] for x in items):raise ValueError('wrong recording')
        state=people['excluded'].get(k) or verdict(t,items,k in conflict)
        result.append(dict(track=k,source_sha256=t['source_sha256'],view=t['view'],state=state,observations=items))
    counts=Counter(r['state'] for r in result)
    print(counts)
    tmp=OUT/'automatic.tmp'
    tmp.write_text(json.dumps(dict(diagnostic_only=True,teacher=REV,detector=people['weights'],
           inputs_sha256=sha(OUT/'people.json'),registry_sha256=sha(R/'registry.sqlite'),
           prompts=PROMPTS,counts=counts,rows=result),allow_nan=False))
    tmp.replace(OUT/'automatic.json')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract',action='store_true',help='refresh original-frame evidence')
    if parser.parse_args().extract or not (OUT/'people.json').exists():
        extract()
    assess()
