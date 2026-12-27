"""Feed the frozen detections through the original extraction function."""
from types import SimpleNamespace
import cv2
import torch
from v3_concurrent_extract import DEST,read,sha,dump,source,ROOT
from v3_dvids_motion import extract


class Replay:
    def __init__(self,observations):
        self.rows=iter(observations)

    def predict(self,images,**options):
        results=[]
        for image in images:
            det=next(self.rows)['detections']
            boxes=torch.tensor([b for b,c in det],dtype=torch.float64).reshape(-1,4)
            conf=torch.tensor([c for b,c in det],dtype=torch.float64)
            results.append(SimpleNamespace(boxes=SimpleNamespace(xyxyn=boxes,conf=conf)))
        return results


def compare(control,current):
    if len(control)!=len(current):raise ValueError('window count changed')
    for a,b in zip(control,current,strict=True):
        for key in ('frames','boxes','track','times','view'):
            if a[key]!=b[key]:raise ValueError('changed '+key)
        torch.testing.assert_close(a['x'],b['x'],rtol=0,atol=0)


def run(batch):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    folder=DEST/batch
    out=folder/'parity'
    out.mkdir(exist_ok=True)
    for p in sorted(folder.glob('*.pt')):
        uid=p.stem
        row,meta,audit=source(batch,uid)
        summary=read(p.with_suffix('.json'))
        key=dict(input=sha(p),code=sha(__file__),original=sha(ROOT/'scripts/v3_dvids_motion.py'))
        if (summary['digest']!=key['input'] or summary['key']['metadata']!=meta or
            summary['key']['audit']!=audit or summary['key']['source']!=row['sha256']):
            raise ValueError('changed source')
        dest=out/(uid+'.json')
        if dest.exists():
            if read(dest)['key']!=key:raise ValueError('changed parity input')
            continue
        data=torch.load(p,weights_only=True)
        replay=Replay(data['observations'])
        baseline=extract(row,replay,{},device='cpu')['windows']
        if next(replay.rows,None) is not None:raise ValueError('extra observations')
        compare(baseline,data['old'])
        dump(dest,dict(key=key,exact_windows=len(baseline),observations=len(data['observations']),diagnostic_only=True))
        print(uid,len(baseline),flush=True)


if __name__=='__main__':
    import sys
    run('rescue_pool' if '--pool' in sys.argv else 'rescue_surf')
