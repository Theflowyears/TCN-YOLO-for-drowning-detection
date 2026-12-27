"""Recover pre-NMS evidence on the frozen false-red clip. Diagnostic only."""
import cv2,torch
from ultralytics import YOLO
from v3_infer import O,CFG,sha,read
from drone_rescue.inference.joint import predict_tiled,predict_detections
from v3_sources import dump


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    detector=read(CFG)['motion']['detector']
    if sha(detector['path'])!=detector['sha256']:raise ValueError('detector mismatch')
    path=O/'tracking/E19/motion.json'
    if sha(path)!=read(O/'evaluation/E26/report.json')['checksum']['motion']:raise ValueError('cache mismatch')
    clip=read(path)['rows'][10]
    if sha(clip['video'])!=clip['video_sha256']:raise ValueError('source changed')
    model=YOLO(detector['path'])
    cap=cv2.VideoCapture(clip['video'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    dest=O/'tracking/tile_probe'
    dest.mkdir(exist_ok=True)
    try:
        for tick in sorted(clip['tracking'],key=lambda x:abs(x['frame']-159)):
            f=tick['frame']
            out=dest/f'{f}.json'
            if out.exists():continue
            absolute=clip['start_frame']+f
            cap.set(1,absolute)
            ok,im=cap.read()
            if not ok or abs(cap.get(1)-absolute-1)>.5:raise ValueError('frame mismatch')
            raw=[]
            def detect(views):
                detections=predict_detections(model,views,confidence=.06,imgsz=640,device='cpu')
                raw.extend([[dict(cls=d.class_id,box=d.bbox,confidence=d.confidence) for d in part] for part in detections])
                return detections
            merged=predict_tiled(detect,[im])[0]
            dump(out,dict(frame=f,source=clip['video_sha256'],start=clip['start_frame'],detector=detector['sha256'],
                          shape=list(im.shape),views=raw,merged=[d.bbox for d in merged],diagnostic_only=True))
            print(f,len(merged),flush=True)
    finally:cap.release()


if __name__=='__main__':main()
