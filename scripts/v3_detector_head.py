"""One-group detector head intervention. No admission to production or motion supervision."""
import os
os.environ['YOLO_OFFLINE']='true'
import time
from pathlib import Path
import cv2
import torch
import numpy as np
from ultralytics import YOLO, __version__
from ultralytics.cfg import get_cfg
from v3_detector_frames import OUT, prepare, read, sha, dump, validate, recording

PINS={'yolo26m':'190ebe316e352a4150e451aa5b59647621e2ef4ad10d4ae32d52c0a93355ac0c',
      'yolov8m':'fcd344c8a6b58617e15fae3c94fa568659d6b031514e8f5e38a6c8832f4cf750'}
EPOCHS=3


def image_labels(image,labels):
    h,w=image.shape[:2]
    factor=768/max(h,w)
    rw,rh=round(w*factor),round(h*factor)
    tw,th=((v+31)//32*32 for v in (rw,rh))
    dx,dy=(tw-rw)//2,(th-rh)//2
    rgb=np.full((th,tw,3),114,dtype=np.uint8)
    rgb[dy:dy+rh,dx:dx+rw]=cv2.resize(image,(rw,rh))[:,:,::-1]
    truth=[]
    for line in labels.splitlines():
        c,x,y,bw,bh=map(float,line.split())
        if c!=0 or not (0<x<1 and 0<y<1 and 0<bw<=1 and 0<bh<=1):
            raise ValueError('invalid person label')
        truth.append([(x*rw+dx)/tw,(y*rh+dy)/th,bw*rw/tw,bh*rh/th])
    if not truth:raise ValueError('missing person')
    return torch.from_numpy(rgb).permute(2,0,1).float()/255.,torch.tensor(truth)


def init(name):
    path=Path('weights/pretrained')/(name+'_person1c.pt')
    if sha(path)!=PINS[name]:raise ValueError('unexpected initialization')
    wrapper=YOLO(path)
    model=wrapper.model.float().eval()
    model.requires_grad_(False)
    head=model.model[-1]
    if head.nc!=1 or model.names[0].lower()!='person':raise ValueError('wrong classes')
    for module in ('cv2','cv3','one2one_cv2','one2one_cv3'):
        if hasattr(head,module):getattr(head,module).requires_grad_(True)
    model.args=get_cfg(overrides=dict(epochs=EPOCHS,imgsz=768,batch=2))
    return wrapper


def pyramid(model,rows):
    outputs=[]
    head=model.model[-1]
    def capture(_,args):
        outputs.append(tuple(f.detach() for f in args[0]))
    handle=head.register_forward_pre_hook(capture)
    targets=[]
    try:
        with torch.no_grad():
            for r in rows:
                if r['split']!='train':raise ValueError('holdout in training')
                x,y=image_labels(cv2.imread(str(OUT/r['image'])),(OUT/r['label']).read_text())
                model(x.unsqueeze(0))
                targets.append(y)
    finally:
        handle.remove()
    if len(outputs)!=len(rows):raise ValueError('missing embedding')
    return outputs,targets


def step(head,criterion,opt,cache,ids):
    tensors,targets=cache
    feats=[torch.cat(p) for p in zip(*(tensors[i] for i in ids),strict=True)]
    indices=torch.cat([torch.full((len(targets[i]),),j) for j,i in enumerate(ids)])
    labels=dict(batch_idx=indices,cls=torch.zeros(len(indices),1),bboxes=torch.cat([targets[i] for i in ids]))
    opt.zero_grad(set_to_none=True)
    loss=criterion(head(feats),labels)[0].sum()/len(ids)
    if not torch.isfinite(loss):raise ValueError('invalid loss')
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True)
    if norm<=0:raise ValueError('no gradient')
    opt.step()
    return float(loss.detach())


def fit(name,rows,folder,plan):
    wrapper=init(name)
    model=wrapper.model
    head=model.model[-1]
    optimizer=torch.optim.AdamW((p for p in head.parameters() if p.requires_grad),lr=.0003)
    criterion=model.init_criterion()
    # Keep running statistics fixed for these very small batches.
    head.training=True
    features=None
    history=[]
    for epoch in range(EPOCHS):
        p=folder/f'epoch_{epoch}.pt'
        receipt=folder/f'epoch_{epoch}.json'
        key=dict(plan=plan,epoch=epoch,previous=history[-1]['sha256'] if history else None)
        if receipt.exists() and (not p.exists() or read(receipt)!=dict(key=key,digest=sha(p))):
            raise ValueError('checkpoint digest mismatch')
        if not p.exists():
            start=time.monotonic()
            if features is None:features=pyramid(model,rows)
            ids=torch.randperm(len(rows),generator=torch.Generator().manual_seed(42+epoch)).tolist()
            losses=[step(head,criterion,optimizer,features,ids[i:i+2]) for i in range(0,len(ids),2)]
            torch.save(dict(key=key,head=head.state_dict(),optimizer=optimizer.state_dict(),
                        loss=sum(losses)/len(losses),seconds=time.monotonic()-start),p.with_suffix('.tmp'))
            p.with_suffix('.tmp').rename(p)
        blob=torch.load(p,map_location='cpu',weights_only=True)
        if blob['key']!=key:raise ValueError('wrong checkpoint')
        if not receipt.exists():dump(receipt,dict(key=key,digest=sha(p)))
        head.load_state_dict(blob['head'])
        optimizer.load_state_dict(blob['optimizer'])
        if hasattr(criterion,'update'):criterion.update()
        history.append(dict(**key,sha256=sha(p),loss=blob['loss'],seconds=blob['seconds']))
        print(name,history[-1],flush=True)
    model.eval()
    model.args=vars(model.args)
    final=folder/'diagnostic.pt'
    if not final.exists():
        tmp=folder/'diagnostic.tmp.pt'
        wrapper.save(tmp)
        tmp.rename(final)
    reloaded=YOLO(final).model
    for k,v in model.state_dict().items():
        if not torch.equal(v.half().float() if v.is_floating_point() else v,reloaded.state_dict()[k]):
            raise ValueError('export mismatch '+k)
    return history


def score(rows,threshold):
    from drone_rescue.tracking.geometry import iou
    candidates=sorted(((p['score'],i,p['box']) for i,r in enumerate(rows) for p in r['pred']),
                      key=lambda item:-item[0])
    targets=[list(r['truth']) for r in rows]
    n=sum(map(len,targets))
    if not n:raise ValueError('empty validation')
    hits=0
    points=[]
    strong=correct=0
    for rank,(conf,i,box) in enumerate(candidates,1):
        overlap,j=max(((iou(box,b),j) for j,b in enumerate(targets[i])),default=(0,None))
        if overlap>=threshold:
            hits+=1
            targets[i].pop(j)
        if conf>=.18:
            strong+=1
            correct=hits
        points.append((hits/n,hits/rank))
    ap=sum(max((p for r,p in points if r>=k/100),default=0.) for k in range(101))/101
    return dict(ap101=ap,truth=n,hits=correct,false=strong-correct,recall=correct/n)


def predict(weights,rows):
    detector=YOLO(weights)
    output=[]
    for r in rows:
        if r['split']!='val':raise ValueError('training input in evaluation')
        truth=[]
        for line in (OUT/r['label']).read_text().splitlines():
            _,x,y,w,h=map(float,line.split())
            truth.append([x-w/2,y-h/2,x+w/2,y+h/2])
        result,=detector.predict(str(OUT/r['image']),imgsz=768,device='cpu',conf=.001,iou=.7,
                                 rect=True,verbose=False,save=False)
        pred=[dict(box=b,score=s) for b,s in zip(result.boxes.xyxyn.tolist(),result.boxes.conf.tolist(),strict=True)]
        output.append(dict(clip=r['clip'],frame=r['frame'],sha256=r['image_sha'],truth=truth,pred=pred))
    return output


def dataset_check(manifest):
    from v3_detector_frames import GROUP, ANN, keyframes, pick
    from v3_mob_ssl import inventory, schedule
    if (manifest['group']!=GROUP or manifest['diagnostic_only'] is not True
        or manifest['approved_frames'] or manifest['blind']):
        raise ValueError('only diagnostic publisher frames')
    frames=keyframes(read(ANN))
    expected={}
    for path,member,source,excluded,_ in inventory():
        cap=cv2.VideoCapture(str(path))
        try:
            fps=cap.get(cv2.CAP_PROP_FPS)
        finally:
            cap.release()
        windows=list(schedule([r[2] for r in source],fps,excluded))
        allocated={f for _,seq in windows for f,_ in seq}
        ranges=[(seq[0][0],seq[-1][0]) for _,seq in windows]
        valid={f:n for f,n in frames[path.stem].items() if any(a<=f<=b for a,b in ranges)}
        for f in pick(valid,allocated,source):
            expected[path.stem,f]=(member['sha256'],source[f][2],f/fps)
    from v3_detector_frames import labels
    for r in manifest['rows']:
        digest,boxes,time_s=expected.pop((r['clip'],r['frame']))
        if (r['source']!=digest or r['tracks']!=sorted(boxes) or abs(time_s-r['seconds'])>.05
            or (OUT/r['label']).read_text()!=labels(boxes)):
            raise ValueError('publisher alignment changed')
    if expected:raise ValueError('missing keyframes')


def run():
    import psutil
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    manifest=prepare()
    dataset_check(manifest)
    rows=manifest['rows']
    train=[r for r in rows if r['split']=='train']
    val=[r for r in rows if r['split']=='val']
    key=dict(manifest=sha(OUT/'manifest.json'),code=sha(__file__),torch=str(torch.__version__),
        ultralytics=__version__,seed=42,epochs=EPOCHS,weights=PINS,diagnostic_only=True,approved_frames=0,blind=0,
        hypothesis='Publisher person keyframes improve localization under strong MOBDrone miss rate',
        variable='fine-tune detector head only vs same COCO person initialization',
        gate='increase AP50 and recall at .18 without extra false detections on both arms',
        limits='single day, positive keyframes only, no behavior labels, recording number split only')
    plan=OUT/'plan.json'
    if plan.exists() and read(plan)!=key:raise ValueError('changed experiment')
    dump(plan,key)
    results={}
    for name in PINS:
        folder=OUT/name
        folder.mkdir(exist_ok=True)
        history=fit(name,train,folder,sha(plan))
        arms={}
        for arm,weights in [('before',Path('weights/pretrained')/(name+'_person1c.pt')),
                            ('after',folder/'diagnostic.pt')]:
            fp=folder/(arm+'.json')
            params=dict(plan=sha(plan),weights=sha(weights))
            if not fp.exists():
                start=time.monotonic()
                output=predict(weights,val)
                dump(fp,dict(params=params,rows=output,seconds=time.monotonic()-start))
            evidence=read(fp)
            if (evidence['params']!=params or
                [r['sha256'] for r in evidence['rows']]!=[r['image_sha'] for r in val]):
                raise ValueError('wrong predictions')
            arms[arm]=dict(sha256=sha(fp),weights=params['weights'],seconds=evidence['seconds'],
                    iou30=score(evidence['rows'],.30),iou50=score(evidence['rows'],.50))
        a,b=arms['before']['iou50'],arms['after']['iou50']
        passed=b['ap101']>a['ap101'] and b['recall']>a['recall'] and b['false']<=a['false']
        results[name]=dict(history=history,arms=arms,passed=passed)
        print(name,arms,flush=True)
    validate(rows)
    report=dict(diagnostic_only=True,approved_frames=0,blind=0,plan=sha(plan),results=results,device='cpu',
                peak_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None),
                passed=all(v['passed'] for v in results.values()),counts=manifest['counts'])
    dest=OUT/'report.json'
    if dest.exists():
        prev=read(dest)
        if any(prev[k]!=v for k,v in report.items() if k!='peak_bytes'):
            raise ValueError('detector replay changed')
    else:
        dump(dest,report)
    print('complete',report['counts'],report['passed'])


if __name__=='__main__':
    run()
