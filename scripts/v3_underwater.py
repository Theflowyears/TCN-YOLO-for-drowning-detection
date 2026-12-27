"""Independent underwater crop diagnostic. No temporal or aerial claims."""
import hashlib,json,zipfile
from pathlib import Path
from collections import Counter
import torch,cv2,numpy as np
from torchvision.models import mobilenet_v2,MobileNet_V2_Weights
from run_v3 import O,read,sha

D=Path('data/external/uddd_v2')
OUT=O/'semantic/underwater'
LABELS=['Swimming','Struggling','Drowning']


def extract(path):
    src=read(D/'source.json')
    with (D/src['file']).open('rb') as f:
        if src['license']!='cc-by-4.0' or hashlib.file_digest(f,'md5').hexdigest()!=src['md5']:
            raise ValueError('source mismatch')
    net=mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).eval().cuda()
    net.classifier=torch.nn.Identity()
    cv2.setNumThreads(1)
    rows=[]
    batch=[]
    features=[]
    def flush():
        with torch.inference_mode():
            x=torch.from_numpy(np.stack(batch)).cuda().permute(0,3,1,2).float()/255.
            x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
            features.append(net(x).cpu())
        batch.clear()
    with zipfile.ZipFile(D/src['file']) as z:
        if z.read('datasets/labels/train/classes.txt').decode().splitlines()!=LABELS:raise ValueError('wrong labels')
        seen=set()
        for n in sorted(z.namelist()):
            if not n.startswith('datasets/images/train/frame_') or not n.endswith('.jpg'):continue
            label=z.read(n.replace('/images/','/labels/')[:-4]+'.txt').decode().split()
            k,x,y,w,h=map(float,label)
            if k not in range(3) or not(0<x<1 and 0<y<1 and 0<w<=1 and 0<h<=1):raise ValueError('box error')
            raw=z.read(n)
            digest=hashlib.sha256(raw).hexdigest()
            if digest in seen:continue
            seen.add(digest)
            im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            height,width=im.shape[:2]
            half=.65*max(w*width,h*height)
            crop=im[max(0,int(y*height-half)):int(y*height+half),max(0,int(x*width-half)):int(x*width+half)]
            batch.append(cv2.cvtColor(cv2.resize(crop,(224,224)),cv2.COLOR_BGR2RGB))
            rows.append(dict(frame=int(Path(n).stem.split('_')[-1]),label=int(k),sha256=digest))
            if len(batch)==32:flush()
        if batch:flush()
    torch.save(dict(source=src,rows=rows,x=torch.cat(features),diagnostic_only=True,code=sha(__file__)),path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/'features.pt'
    if not p.exists():extract(p)
    data=torch.load(p,weights_only=True)
    if data['code']!=sha(__file__):raise ValueError('stale features')
    rows=data['rows']
    x=data['x']
    y=torch.tensor([r['label'] for r in rows])
    scores=[]
    for fold in range(5):
        tr=[];va=[]
        for k in range(3):
            ids=sorted((i for i,r in enumerate(rows) if r['label']==k),key=lambda i:rows[i]['frame'])
            left,right=len(ids)*fold//5,len(ids)*(fold+1)//5
            va.extend(ids[left:right])
            tr.extend(ids[:max(0,left-32)]+ids[right+32:])
        assert not set(tr)&set(va)
        torch.manual_seed(42)
        head=torch.nn.Linear(x.size(1),3)
        opt=torch.optim.AdamW(head.parameters(),lr=.005)
        for _ in range(20):
            opt.zero_grad()
            loss=torch.nn.functional.cross_entropy(head(x[tr]),y[tr])
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred=head(x[va]).argmax(1)
            cm=torch.bincount(y[va]*3+pred,minlength=9).view(3,3)
            ba=(cm.diag()/cm.sum(1)).mean().item()
        scores.append(dict(fold=fold,train=len(tr),validation=len(va),matrix=cm.tolist(),balanced_accuracy=ba))
        torch.save(dict(state=head.state_dict(),classes=LABELS,diagnostic_only=True,fold=fold,source=sha(p)),OUT/f'fold{fold}.pt')
    report=dict(diagnostic_only=True,classes=LABELS,counts=Counter(r['label'] for r in rows),
          source=data['source'],folds=scores,mean_balanced_accuracy=sum(r['balanced_accuracy'] for r in scores)/5,
          limitation='Within publisher train split only. Source grouping unknown, frame indices confounded with class. No transfer or temporal labels.')
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    print(report['counts'],report['mean_balanced_accuracy'])


if __name__=='__main__':main()
