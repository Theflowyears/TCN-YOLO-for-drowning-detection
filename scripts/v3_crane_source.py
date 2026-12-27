"""Fixed dark-water localization probes. No behavior annotations or fitting."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import cv2

O=Path('outputs/experiments/dual_v3')
OUT=O/'tracking/crane'
SRC=Path('data/external/dvids_water_rescue/488294.mp4')
SHA='80e64e30080af26166a9cc7fa8a137f742a539bd443b86bd4d6d286a138efda2'
START=270
END=1260
CLIP=OUT/'contrast_ntsc.avi'
# Coarse regions from first-pass inspection at 320x240, independent of inference.
# Image may contain more than one swimmer. Only test whether a box covers this region.
REGIONS={
    390:(99,136,117,153),405:(95,137,115,154),420:(91,134,111,152),435:(94,126,114,145),
    450:(95,117,124,138),465:(97,108,125,130),480:(98,101,126,122),495:(96,94,121,119),
    510:(92,91,117,122),525:(89,99,115,129),540:(92,110,122,139),555:(95,121,133,151),
}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def region(frame):
    return [v/d for v,d in zip(REGIONS[frame],(320,240,320,240))]


def enhance(image,clahe):
    yuv=cv2.cvtColor(image,cv2.COLOR_BGR2YCrCb)
    yuv[:,:,0]=clahe.apply(yuv[:,:,0])
    return cv2.cvtColor(yuv,cv2.COLOR_YCrCb2BGR)


def prepare():
    if sha(SRC)!=SHA or shutil.disk_usage('.').free<27*1024**3:
        raise ValueError('source digest or reserve')
    OUT.mkdir(parents=True,exist_ok=True)
    if CLIP.exists():
        raise FileExistsError(CLIP)
    cap=cv2.VideoCapture(str(SRC))
    fps=cap.get(cv2.CAP_PROP_FPS)
    writer=cv2.VideoWriter(str(CLIP),cv2.VideoWriter_fourcc(*'FFV1'),fps,(640,480))
    clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8))
    expected=hashlib.sha256()
    try:
        if not writer.isOpened():
            raise ValueError('FFV1 unavailable')
        for f in range(END):
            if not cap.grab():
                raise ValueError('short source')
            if f>=START:
                ok,image=cap.retrieve()
                if not ok or image.shape!=(480,640,3) or abs(cap.get(0)/1000-f/fps)>.005:
                    raise ValueError('source alignment')
                value=enhance(image,clahe)
                writer.write(value)
                expected.update(value)
    finally:
        writer.release()
        cap.release()
    # OpenCV's AVI muxer rounds this source to 2997/100. Restore the exact
    # stream timebase on our newly written single-stream diagnostic copy.
    with CLIP.open('r+b') as fp:
        prefix=fp.read(512)
        index=prefix.index(b'strh')
        if prefix[index+8:index+16]!=b'vidsFFV1' or fps!=30000/1001:
            raise ValueError('unexpected AVI or source clock')
        if struct.unpack_from('<II',prefix,index+28)==(100,2997):
            fp.seek(index+28)
            fp.write(struct.pack('<II',1001,30000))
    cap=cv2.VideoCapture(str(CLIP))
    actual=hashlib.sha256()
    try:
        if abs(cap.get(5)-fps)>1e-6:
            raise ValueError('fps changed')
        for i in range(END-START):
            ok,image=cap.read()
            if not ok or abs(cap.get(0)/1000-i/fps)>.005:
                raise ValueError('contrast clock mismatch')
            actual.update(image)
        if cap.grab() or actual.digest()!=expected.digest():
            raise ValueError('lossless verification failed')
    finally:
        cap.release()
    meta=dict(source_sha256=SHA,contrast_sha256=sha(CLIP),frames=END-START,start=START,
              fps=fps,code=sha(Path(__file__)),opencv=cv2.__version__,pixels=actual.hexdigest(),
              diagnostic_only=True,approved_frames=0,blind=0)
    with (OUT/'source.json').open('x') as fp:
        json.dump(meta,fp,indent=2)
    print(meta)


if __name__=='__main__':
    prepare()
