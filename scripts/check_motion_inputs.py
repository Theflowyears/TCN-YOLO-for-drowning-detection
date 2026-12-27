"""Replay identical annotated boxes through the online TCN input path and offline builder."""
from types import SimpleNamespace
from collections import deque
import cv2
import torch
import json
from prepare_dual import O,read,sha
from scripts.build_training_index import examples
from drone_rescue.inference.joint import JointScorer
from drone_rescue.temporal.tcn import load_tcn_checkpoint


@torch.inference_mode()
def main():
    d=torch.load(O/'paired_raw.pt',weights_only=True)
    if d['source_manifest_sha256']!=sha(O/'manual.json'):
        raise ValueError('changed manifest')
    model=JointScorer.__new__(JointScorer)
    model.device=torch.device('cpu')
    model.feature_dim=32
    model.use_motion=model.cooperative=True
    model.use_multimodal=False
    model.window,model.min_length,model.confidence=16,3,.18
    model.backbone=None
    model.aerial=None
    checked=0
    max_feat=max_score=0.
    for track in read(O/'manual.json'):
        if sha(track['path'])!=track['source_sha256']:
            raise ValueError('changed video')
        model.temporal,meta=load_tcn_checkpoint(O/(track['view']+'.pth'),device='cpu')
        model.temporal.eval()
        model.temperature=meta['temperature']
        recorded=[]
        hook=model.temporal.register_forward_pre_hook(lambda _,args:recorded.append(args))
        windows={r['frames'][-1]:(r['frames'],x) for r,x in zip(d['records'],d['motion'],strict=True)
                 if r['track']==track['track_id']}
        cap=cv2.VideoCapture(track['path'])
        fps=cap.get(cv2.CAP_PROP_FPS)
        frames=deque(maxlen=16)
        histories,patches,gates={},{},{}
        try:
            for f,t,box,*_ in examples(track['path'],track['anchors'],10):
                if frames and (f-frames[-1])/fps>.400001:
                    frames.clear()
                    histories.clear()
                    patches.clear()
                    gates.clear()
                frames.append(f)
                if not cap.set(cv2.CAP_PROP_POS_FRAMES,f):
                    raise ValueError('seek')
                ok,frame=cap.read()
                if not ok:
                    raise ValueError('decode')
                obs=SimpleNamespace(last_index=f,track_id='t',bbox=box,samples=[],last_confidence=.9)
                model._score_frame(frame,f,[obs],histories,30/fps,patches=patches,gates=gates)
                if f not in windows:
                    continue
                expected,x=windows[f]
                got,mask=recorded[-1]
                if list(frames)!=expected or not mask.all():
                    raise ValueError('frame mapping mismatch')
                max_feat=max(max_feat,float((got[0]-x).abs().max()))
                for online,offline in zip(model.temporal(got,mask),model.temporal(x[None],mask)):
                    diff=(online/meta['temperature']).softmax(-1)-(offline/meta['temperature']).softmax(-1)
                    max_score=max(max_score,float(diff.abs().max()))
                checked+=1
        finally:
            hook.remove()
            cap.release()
    result=dict(checked=checked,expected=len(d['records']),max_feature=max_feat,max_score=max_score)
    print(result)
    (O/'input_parity.json').write_text(json.dumps(result))
    if checked!=len(d['records']) or max_score>1e-4:
        raise ValueError('mismatch')


if __name__=='__main__':
    main()
