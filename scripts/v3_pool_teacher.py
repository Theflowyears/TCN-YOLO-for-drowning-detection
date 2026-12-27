"""Diagnostic pool behavior teacher. Do not infer chronology from filenames."""
import json,zipfile
from collections import Counter
import cv2,torch,numpy as np,yaml
from torchvision.models import mobilenet_v2,MobileNet_V2_Weights
from v3_underwater import O,sha,read
from v3_pair import align

OUT=O/'semantic/pool'
ARCHIVE=O/'acquisition/kaggle/nvbangg_yolo-drowning-dataset/v1.zip'


def continuity(frames):
    prev=[]
    last=None
    longest=possible=matched=0
    for fid,boxes in frames:
        lengths=[1]*len(boxes)
        if last is not None and fid==last+1:
            possible+=len(boxes)
            links=align([dict(gt=b) for b in boxes],prev)
            for i,d in enumerate(links):
                if d:
                    lengths[i]=d['length']+1
                    matched+=1
        longest=max([longest]+lengths)
        prev=[dict(track_id=i,box=b,length=lengths[i]) for i,b in enumerate(boxes)]
        last=fid
    return dict(best_run=longest,matched=matched,possible=possible)


def encode(net,images):
    with torch.no_grad():
        x=torch.from_numpy(np.stack(images)).cuda().permute(0,3,1,2).float()/255
        x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        return net(x).cpu()


def extract(net,archive):
    by_group={}
    samples=[]
    batch=[]
    features=[]
    with zipfile.ZipFile(archive) as z:
        if yaml.safe_load(z.read('data.yaml'))['names']!={0:'drowning',1:'not_drowning'}:raise ValueError('category mismatch')
        for n in sorted(z.namelist()):
            if not n.startswith('images/train/') or not n.endswith('.jpg'):continue
            group,f=n[:-4].rsplit('_',1)
            labels=z.read(n.replace('images','labels')[:-4]+'.txt').decode().splitlines()
            boxes=[]
            im=cv2.imdecode(np.frombuffer(z.read(n),np.uint8),cv2.IMREAD_COLOR)
            h,w=im.shape[:2]
            for line in labels:
                c,x,y,bw,bh=map(float,line.split())
                if c not in (0,1) or not(0<=x<=1 and 0<=y<=1 and 0<bw<=1 and 0<bh<=1):raise ValueError('invalid label')
                b=[max(0,x-bw/2),max(0,y-bh/2),min(1,x+bw/2),min(1,y+bh/2)]
                boxes.append(b)
                half=.65*max(bw*w,bh*h)
                crop=im[max(0,int(y*h-half)):int(y*h+half),max(0,int(x*w-half)):int(x*w+half)]
                batch.append(cv2.cvtColor(cv2.resize(crop,(224,224)),cv2.COLOR_BGR2RGB))
                samples.append(dict(group=group,frame=int(f),box=b,label=1-int(c)))
                if len(batch)>=32:
                    features.append(encode(net,batch))
                    batch.clear()
            by_group.setdefault(group,[]).append((int(f),boxes))
        if batch:features.append(encode(net,batch))
    return dict(traces={g:continuity(v) for g,v in by_group.items()},rows=samples,x=torch.cat(features))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    meta=read(ARCHIVE.with_suffix('.json'))
    if meta['sha256']!=sha(ARCHIVE) or meta['license_hint']!='MIT':raise ValueError('changed inputs')
    net=mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).eval().cuda()
    net.classifier=torch.nn.Identity()
    cache=OUT/'features.pt'
    if not cache.exists():
        pack=extract(net,ARCHIVE)
        torch.save(dict(**pack,code=sha(__file__),source=meta['sha256']),cache)
    data=torch.load(cache,weights_only=True)
    if data['code']!=sha(__file__) or data['source']!=meta['sha256']:raise ValueError('stale features')
    x=data['x']
    y=torch.tensor([r['label'] for r in data['rows']])
    groups=sorted(data['traces'])
    parts=torch.tensor([groups.index(r['group'])%5 for r in data['rows']])
    trials=[]
    predictions=[]
    teacher=O/'annotation/teacher'
    records=read(teacher/'people.json')['observations']
    crops=[]
    for r in records:
        p=teacher/'crops'/r['file']
        if sha(p)!=r['sha256']:raise ValueError('changed crop')
        crops.append(cv2.cvtColor(cv2.resize(cv2.imread(str(p)),(224,224)),cv2.COLOR_BGR2RGB))
    held=torch.cat([encode(net,crops[i:i+32]) for i in range(0,len(crops),32)])
    for fold in range(5):
        torch.manual_seed(42)
        tr=parts!=fold
        va=~tr
        model=torch.nn.Linear(x.shape[1],2)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.005)
        weight=1/torch.bincount(y[tr]).float()
        for _ in range(20):
            optimizer.zero_grad()
            loss=torch.nn.functional.cross_entropy(model(x[tr]),y[tr],weight=weight)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            pred=model(x[va]).argmax(1)
            cm=torch.bincount(2*y[va]+pred,minlength=4).reshape(2,2)
            ba=(cm.diag()/cm.sum(1)).mean().item()
            predictions.append(model(held).softmax(1)[:,1])
        trials.append(dict(fold=fold,groups=groups[fold::5],balanced_accuracy=ba,matrix=cm.tolist()))
        torch.save(dict(diagnostic_only=True,positive='drowning',source=data['source'],state=model.state_dict(),
                        validation=groups[fold::5]),OUT/f'fold{fold}.pt')
    with (OUT/'review_scores.jsonl').open('w') as fp:
        for row,values in zip(records,torch.stack(predictions,1).tolist(),strict=True):
            print(json.dumps(dict(**row,probabilities=values)),file=fp)
    tr=list(data['traces'].values())
    result=dict(diagnostic_only=True,source=meta,group_count=len(groups),boxes=len(y),
        matched=sum(t['matched'] for t in tr),possible=sum(t['possible'] for t in tr),
        longest=max(t['best_run'] for t in tr),folds=trials,mean_ba=sum(r['balanced_accuracy'] for r in trials)/5,
        limitation='Kaggle train filenames only. No verified timebase, actor/session isolation or application-domain validation.')
    (OUT/'report.json').write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k not in ('source','folds')})


if __name__=='__main__':main()
