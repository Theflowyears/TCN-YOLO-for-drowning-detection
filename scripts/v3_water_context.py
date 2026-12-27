"""Window-level water context screen only. No class or event truth."""
from collections import Counter
import sys
import torch
import cv2
import numpy as np
from run_v3 import ROOT,read,sha
from v3_dvids_motion import D,OUT
from v3_sources import dump
from v3_teacher import OUT as TEACHER,REV,fetch

PROMPTS=['a swimmer in a swimming pool','a person floating in open water','a person swimming in a river',
         'a person standing on dry land','people standing beside a pool','a crew member on a boat',
         'a person inside a helicopter','equipment and scenery with no person']


def screen(scores):
    s=np.asarray(scores)
    if s.shape!=(3,len(PROMPTS)) or not np.isfinite(s).all():raise ValueError('incomplete context')
    margin=s[:,:3].max(1)-s[:,3:].max(1)
    if (margin>.01).all():return 'consistent_water'
    if (margin<-.01).all():return 'likely_other'
    return 'uncertain'


def encoder():
    fetch()
    sys.path.insert(0,str(TEACHER/'lib'))
    from tokenizers import Tokenizer
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    def model(name):
        return ort.InferenceSession(str(TEACHER/(name+'_model_quantized.onnx')),sess_options=opts,providers=['CPUExecutionProvider'])
    def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
    text=model('text')
    vision=model('vision')
    tok=Tokenizer.from_file(str(TEACHER/'tokenizer.json'))
    tok.enable_padding(pad_id=49407,pad_token='<|endoftext|>')
    tokens=tok.encode_batch(PROMPTS)
    inputs=dict(input_ids=np.array([x.ids for x in tokens],dtype=np.int64),
                attention_mask=np.array([x.attention_mask for x in tokens],dtype=np.int64))
    emb=norm(text.run(None,{i.name:inputs[i.name] for i in text.get_inputs()})[0])
    prep=read(TEACHER/'preprocessor_config.json')
    def encode(images):
        x=(np.stack(images)/255.-prep['image_mean'])/prep['image_std']
        return norm(vision.run(None,dict(pixel_values=x.transpose(0,3,1,2).astype('float32')))[0])@emb.T
    return encode


def crops(path,windows):
    indices={w['frames'][i]:w['boxes'][i] for w in windows for i in (0,7,15)}
    if len(indices)!=3*len(windows):raise ValueError('duplicate samples')
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    try:
        for f in range(max(indices,default=-1)+1):
            if not cap.grab():raise ValueError('short recording')
            if f not in indices:continue
            ok,im=cap.retrieve()
            if not ok:raise ValueError('decode error')
            h,w=im.shape[:2]
            l,t,r,b=indices[f]
            x,y=int((l+r)*w/2),int((t+b)*h/2)
            half=max(1,int(max((r-l)*w,(b-t)*h)))
            patch=im[max(0,y-half):y+half,max(0,x-half):x+half]
            yield cv2.cvtColor(cv2.resize(patch,(224,224)),cv2.COLOR_BGR2RGB)
    finally:cap.release()


def main():
    cv2.setNumThreads(1)
    encode=encoder()
    rows=[]
    for item in read(OUT/'report.json')['rows']:
        uid=item['uid']
        path=ROOT/read(D/(uid+'.json'))['path']
        pt=OUT/(uid+'.pt')
        if sha(pt)!=item['digest'] or sha(path)!=item['sha256']:raise ValueError('changed source')
        ws=sorted(torch.load(pt,weights_only=True)['windows'],key=lambda w:w['frames'][0])
        if not ws:continue
        if any(a['frames'][-1]>=b['frames'][0] for a,b in zip(ws,ws[1:])):raise ValueError('unordered frames')
        images=list(crops(path,ws))
        sims=np.vstack([encode(images[i:i+9]) for i in range(0,len(images),9)])
        for i,w in enumerate(ws):
            s=sims[3*i:3*i+3]
            rows.append(dict(uid=uid,first=w['frames'][0],track=w['track'],scores=s.tolist(),context=screen(s)))
        print(uid,Counter(r['context'] for r in rows if r['uid']==uid),flush=True)
    result=dict(diagnostic_only=True,supervised=0,blind=0,teacher=REV,code=sha(__file__),
                source=sha(OUT/'report.json'),prompts=PROMPTS,counts=Counter(r['context'] for r in rows),rows=rows)
    dump(OUT/'context.json',result)
    print(result['counts'])


if __name__=='__main__':main()
