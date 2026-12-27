"""Make silent review proxies only. Merge overlapping intervals to avoid duplicating media."""
from pathlib import Path
import json, hashlib, shutil, subprocess
from collections import defaultdict
import cv2

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'outputs/experiments'
OUT=P/'dual_v3/annotation'


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def records():
    raw=json.loads((P/'joint_1216/drills_v6_32d/sources.json').read_text())
    used={int(json.loads(r)['track_id']) for r in (P/'dual_v2/tracks.jsonl').read_text().splitlines()}
    return {str(i):r for i,r in enumerate(raw) if i in used}


def metadata(path):
    cap=cv2.VideoCapture(str(path))
    try:
        fps,count=cap.get(5),int(cap.get(7))
        if not (0<fps<500 and count>0):
            raise ValueError('unreadable video '+str(path))
        return fps,count
    finally:
        cap.release()


def build():
    ff=shutil.which('ffmpeg') or next((OUT/'tools').rglob('ffmpeg*.exe'),None)
    if not ff:
        raise RuntimeError('Install ffmpeg or uv pip install --target outputs/experiments/dual_v3/annotation/tools imageio-ffmpeg')
    (OUT/'clips').mkdir(exist_ok=True,parents=True)
    byvideo=defaultdict(list)
    for i,r in records().items():
        byvideo[r['sha256']].append((i,r))
    output={}
    for h,tracks in byvideo.items():
        path=tracks[0][1]['path']
        if sha(path)!=h:
            raise ValueError('changed source '+path)
        fps,n=metadata(path)
        spans=[]
        for i,r in sorted(tracks,key=lambda x:x[1]['anchors'][0][0]):
            a=max(0,int((r['anchors'][0][0]-3)*fps))
            b=min(n,int((r['anchors'][-1][0]+3)*fps)+2)
            if spans and spans[-1][1]>=a:
                spans[-1][1]=max(b,spans[-1][1])
                spans[-1][2].append(i)
            else:
                spans.append([a,b,[i]])
        for a,b,ids in spans:
            if shutil.disk_usage(OUT).free<26*1024**3:
                raise RuntimeError('disk reserve')
            # Malta high-speed MP4 edit lists hide source frames. Preserve the
            # full numbered stream, and do not seek through the edit list.
            high=fps>100
            extra=['-ignore_editlist','1'] if high else []
            target=OUT/'clips'/f'{h[:16]}-{a}-{b}{"-raw" if high else ""}.mp4'
            if not target.exists():
                temp=target.with_suffix('.tmp.mp4')
                subprocess.run([str(ff),'-y','-v','error','-threads','6' if high else '2',*extra,'-ss',str(a/fps),'-i',path,
                    '-frames:v',str(b-a),'-an','-filter_threads','1','-vf','scale=min(1024\\,iw):-2',
                    '-c:v','libx264','-pix_fmt','yuv420p','-threads','2','-preset','ultrafast',
                    '-crf','21','-g','30','-movflags','+faststart',str(temp)],check=True)
                temp.replace(target)
            pf,pn=metadata(target)
            if abs(pf-fps)>.01 or abs(pn-(b-a))>2:
                raise ValueError((target,fps,pf,b-a,pn))
            clip=dict(file=target.relative_to(OUT).as_posix(),start=a,end=b,fps=fps,source_sha256=h,
                      clip_sha256=sha(target),proxy_frames=pn)
            for i in ids:
                output[i]=clip
        print(len(output),flush=True)
    (OUT/'media.json').write_text(json.dumps(output,indent=2))


if __name__=='__main__':
    build()
