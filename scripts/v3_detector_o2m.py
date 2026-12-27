"""Test YOLO26m one-to-many decoding without changing any learned weights or thresholds."""
from pathlib import Path
import torch
from v3_detector_head import OUT,PINS,read,sha,dump,YOLO,score,predict,validate
from drone_rescue.tracking.geometry import iou


def classify(rows):
    duplicates=off_target=0
    for row in rows:
        remaining=list(row['truth'])
        for d in sorted(row['pred'],key=lambda q:-q['score']):
            if d['score']<.18:continue
            value,j=max(((iou(d['box'],b),j) for j,b in enumerate(remaining)),default=(0,None))
            if value>=.3:remaining.pop(j)
            elif any(iou(d['box'],b)>=.3 for b in row['truth']):duplicates+=1
            else:off_target+=1
    return dict(duplicate=duplicates,off_target=off_target)


def run():
    torch.set_num_threads(3)
    manifest=read(OUT/'manifest.json')
    validate(manifest['rows'])
    val=[r for r in manifest['rows'] if r['split']=='val']
    dest=OUT/'o2m'
    dest.mkdir(exist_ok=True)
    base=OUT/'yolo26m'
    key=dict(code=sha(__file__),source=sha(OUT/'plan.json'),parent=sha(base/'after.json'),
             diagnostic_only=True,approved_frames=0,blind=0,
             hypothesis='Duplicate person boxes may be concentrated in the end-to-end head',
             variable='YOLO26m decoding branch only, unchanged confidence and NMS settings')
    plan=dest/'plan.json'
    if plan.exists() and read(plan)!=key:raise ValueError('changed O2M plan')
    dump(plan,key)
    results={}
    for arm,path in [('before',Path('weights/pretrained/yolo26m_person1c.pt')),('after',base/'diagnostic.pt')]:
        parent=read(base/(arm+'.json'))
        if sha(path)!=parent['params']['weights'] or (arm=='before' and sha(path)!=PINS['yolo26m']):
            raise ValueError('changed YOLO26m')
        net=YOLO(path)
        if not net.model.end2end:raise ValueError('not an end-to-end control')
        net.model.end2end=False
        export=dest/(arm+'.pt')
        if not export.exists():net.save(export)
        test=YOLO(export)
        if test.model.end2end:raise ValueError('decoder switch not applied')
        test.model.load_state_dict(net.model.state_dict(),strict=True)
        for k,v in YOLO(export).model.state_dict().items():
            if not torch.equal(v,test.model.state_dict()[k]):raise ValueError('weight change '+k)
        fp=dest/(arm+'.json')
        if not fp.exists():
            dump(fp,dict(weights=sha(export),rows=predict(export,val)))
        evidence=read(fp)
        if evidence['weights']!=sha(export):raise ValueError('wrong export')
        result={}
        for name,rows in [('end2end',parent['rows']),('o2m',evidence['rows'])]:
            if [r['sha256'] for r in rows]!=[r['image_sha'] for r in val]:raise ValueError('wrong val')
            result[name]=dict(iou30=score(rows,.3),iou50=score(rows,.5),**classify(rows))
        results[arm]=dict(source=sha(base/(arm+'.json')),predictions=sha(fp),weights=sha(export),scores=result)
        print(arm,result,flush=True)
    dump(dest/'report.json',dict(plan=sha(plan),results=results,diagnostic_only=True,approved_frames=0,blind=0))


if __name__=='__main__':
    run()
