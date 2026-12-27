"""Run one local video through the two independent research branches."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def check_clock(path,start,end):
    """Validate the same decoder, seek and half-open interval used by joint inference."""
    import cv2
    cap=cv2.VideoCapture(str(path))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps<=0:
            raise ValueError('视频无法读取或帧率无效')
        if start and not cap.set(cv2.CAP_PROP_POS_FRAMES,start):
            raise ValueError('无法定位起始帧')
        count=0
        worst=0.
        previous=None
        tolerance=min(.005,.25/fps)
        while end is None or start+count<end:
            if not cap.grab():
                break
            t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            index=start+count
            if not math.isfinite(t) or (previous is not None and t<=previous):
                raise ValueError(f'第 {index} 帧时间戳缺失或未递增')
            if count==0:
                origin=t
                if abs(origin-start/fps)>=.5/fps:
                    raise ValueError(f'第 {index} 帧起点偏差达到半帧，无法确认定位')
            worst=max(worst,abs(t-origin-count/fps))
            if worst>tolerance:
                raise ValueError(f'第 {index} 帧与固定帧率时钟偏差 {worst:.6f}s，暂停联合推理')
            previous=t
            count+=1
        if not count or (end is not None and start+count!=end):
            raise ValueError('视频区间为空或未完整解码')
        return dict(fps=fps,frames=count,start_frame=start,end_frame=start+count,
                    start_time_s=origin,max_error_s=worst,tolerance_s=tolerance)
    finally:
        cap.release()


def checked_infer(infer,cfg,items,folder,branches,device):
    # Validate the whole batch before either branch writes predictions.
    clocks=[dict(check_clock(r['video'],r['start_frame'],r['end_frame']),
                 video_sha256=r['video_sha256']) for r in items]
    streams=infer(cfg,items,folder,branches,device)
    for name in branches:
        for source,clock,row in zip(items,clocks,streams[name]['rows'],strict=True):
            if (any(row[k]!=source[k] for k in source)
                    or row['frame_count']!=clock['frames'] or row['fps']!=clock['fps']):
                raise ValueError(f'{name} 推理与预检解码不一致，结果无效')
    return streams,clocks


def replay_clocks(cache,rows):
    original=cache/'result.json'
    if not original.is_file():
        return None
    clocks=json.loads(original.read_text(encoding='utf8')).get('clocks')
    if clocks is None:
        return None
    for c,r in zip(clocks,rows,strict=True):
        fps=r['fps']
        if (c['video_sha256']!=r['video_sha256'] or c['start_frame']!=r['start_frame']
                or c['frames']!=r['frame_count'] or c['fps']!=fps
                or c['end_frame']!=r['start_frame']+r['frame_count']
                or not abs(c['start_time_s']-r['start_frame']/fps)<.5/fps
                or not 0<=c['max_error_s']<=min(.005,.25/fps)):
            raise ValueError('缓存时钟与推理记录不匹配')
    return clocks


def launch(video,device='auto',start=0,end=None,highres=False):
    path=Path(video).expanduser().resolve(strict=True)
    if not path.is_file() or start<0 or (end is not None and end<=start):
        raise ValueError('需要有效视频和递增的起止帧')
    env=dict(os.environ, PYTHONPATH=os.pathsep.join(map(str,[ROOT,ROOT/'src'])), PYTHONUTF8='1')
    if (ROOT/'V3_MANIFEST.json').exists():
        manifest=json.loads((ROOT/'V3_MANIFEST.json').read_text(encoding='utf8'))
        for name,digest in manifest['files'].items():
            if not (name.startswith(('scripts/','src/','configs/','rollback/'))):continue
            with (ROOT/name).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                    raise ValueError('包内文件已改变 '+name)
        env['TORCH_HOME']=str(ROOT/'rollback/torch')
    if device=='auto':
        import torch
        device='cuda:0' if torch.cuda.is_available() else 'cpu'
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder=ROOT/'outputs/experiments/dual_v3/videos'/stamp
    folder.mkdir(parents=True,exist_ok=False)
    source=folder/'input.json'
    source.write_text(json.dumps([dict(video=str(path),start_frame=start,end_frame=end)]),encoding='utf8')
    print('研究模式，算法告警仍需人工核实。',device,folder,flush=True)
    cmd=[sys.executable,'scripts/run_v3.py','joint','--device',device,
         '--manifest',str(source),'--out',str(folder/'joint')]
    if highres:cmd.append('--highres')
    subprocess.run(cmd,cwd=ROOT,env=env,check=True)
    result=folder/'joint/result.json'
    report=json.loads(result.read_text(encoding='utf8'))
    row,=report['rows']
    clock,=report['clocks']
    if row['frame_count']!=clock['frames'] or row['fps']!=clock['fps']:
        raise ValueError('推理与预检解码不一致，结果无效')
    (folder/'clock.json').write_text(json.dumps(clock,indent=2),encoding='utf8')
    print('复核页面',ROOT/'web-ui/dual.html')
    print('推理记录',result)
    for event in row['graded']['events']:
        if event['level'] in ('yellow','red'):
            print(f"{clock['start_time_s']+event['frame']/row['fps']:.2f}s",event['track'],event['level'],event['reason'])
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('--device',default='auto',choices=('cpu','cuda:0','auto'))
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--end',type=int)
    parser.add_argument('--highres',action='store_true')
    args=parser.parse_args()
    launch(**vars(args))
