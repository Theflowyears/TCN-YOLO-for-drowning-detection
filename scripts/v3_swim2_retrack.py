"""Re-detect SWIM2 swimmers from full originals. Historical proposal boxes never enter inference."""
from collections import Counter
import cv2
import torch
from v3_infer import infer, CFG, O, inputs, read, sha
from v3_decisions import replay
from v3_auto_review import rows, prepare
from v3_sources import dump
import v3_swim2_clock as clock

OUT = O/'tracking/swim2_retrack'


def summarize(row):
    obs = row['graded']['observations']
    matched = [r for r in obs if r['match']=='stable' and r['valid_motion'] and r['valid_semantic']]
    return dict(frames=row['frame_count'],observations=len(obs),stable=len(matched),
                below_center=sum((r['box'][1]+r['box'][3])*.5>.5 for r in matched),
                verified=sum(bool(r['verified']) for r in matched),
                votes=Counter(r['level'] for r in row['graded']['events']),
                matches=Counter(r['match'] for r in obs))


def run(device):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    cfg=read(CFG)
    sources,jobs,excluded=prepare()
    videos={t['source_sha256'] for t in rows('tracks') if t['batch']=='R04' and t['id'] not in excluded}
    if len(videos)!=3:
        raise ValueError('expected the three isolated SWIM2 controls')
    results=[]
    for h in sorted(videos):
        src=sources[h]
        if (src['group_id']!='malta:held_together' or src['license_hint']!='cc-by-4.0'
                or h not in jobs or sha(src['path'])!=h):
            raise ValueError('wrong original')
        folder=OUT/h
        items=inputs([dict(video=src['path'],video_sha256=h)])
        data={}
        for branch in ('motion','semantic'):
            cache=folder/(branch+'.json')
            execution=read(cache)['device'] if cache.exists() else device
            data.update(infer(cfg,items,folder,(branch,),device=execution))
        timeline=clock.validate_clock(src,data)
        row,=replay(cfg,data)['rows']
        dump(folder/'joint.json',row)
        result=dict(source=h,timeline=timeline,devices={k:d['device'] for k,d in data.items()},
                    **summarize(row),checksums={k:sha(folder/(k+'.json')) for k in (*data,'joint')},
                    seconds={k:d['seconds'] for k,d in data.items()})
        results.append(result)
        print(result,flush=True)
        dump(OUT/'report.json',dict(diagnostic_only=True,approved_frames=0,blind=0,source_groups=1,
             code=sha(__file__),clock_code=sha(clock.__file__),config=sha(CFG),clips=len(results),rows=results,
             limitation='No person or role truth. Below center is a position diagnostic for this camera only.'))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu')
    run(p.parse_args().device)
