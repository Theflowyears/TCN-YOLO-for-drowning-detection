"""Controlled tile seam diagnostic on cached full and crop detections. No tuning."""
from pathlib import Path
import torch
from v3_infer import O,CFG,sha,read,contract,verify,write
from v3_decisions import combine,DualPolicy,score
from drone_rescue.inference.joint import JointScorer
from drone_rescue.tracking.geometry import Detection


def main():
    cfg=read(CFG)
    p=verify(contract(cfg),'motion')
    old=read(O/'evaluation/E26/report.json')
    inputs={}
    for key,folder in [('motion','E19'),('semantic','E25_clock')]:
        path=O/'tracking'/folder/(key+'.json')
        if sha(path)!=old['checksum'][key]:raise ValueError('changed evidence')
        inputs[key]=read(path)['rows'][10]
    clip=inputs['motion']
    if sha(clip['video'])!=clip['video_sha256']:raise ValueError('wrong source')
    views=[]
    for tick in clip['tracking']:
        f=tick['frame']
        cache=read(O/'tracking/tile_probe'/f'{f}.json')
        if (cache['source']!=clip['video_sha256'] or cache['frame']!=f or cache['start']!=clip['start_frame']
            or cache['detector']!=cfg['motion']['detector']['sha256']):raise ValueError('different detector input')
        views.append([[Detection(d['cls'],tuple(d['box']),d['confidence']) for d in part] for part in cache['views']])
    label=read('outputs/joint/maritime-waterborne-rescue-diagnostic.json')[10]
    label['video_sha256']=clip['video_sha256']
    torch.set_num_threads(3)
    scorer=JointScorer(p['detector'],p['temporal'],device='cuda:0',confidence=.18,
        tracking_confidence=.06,cooperative=True,imgsz=640,tiled=True,tile_grid=2,
        aerial_weights=p['aerial'],review_weights=p['review'],pose_weights=p['pose'],
        review_scale=3,temporal_weight=.85,vessel_weights=p['vessel'])
    scorer.context_only=True
    scorer.tracking_stage=cfg['tracking']
    out=O/'evaluation/seams'
    results={}
    for guard,name in [(False,'control'),(True,'guard')]:
        scorer.guard_seams=guard
        it=iter(views)
        scorer._detect_views=lambda images:next(it)
        trace=scorer.score_video(Path(clip['video']),start_frame=clip['start_frame'],end_frame=clip['end_frame'],
                                sample_hz=10,max_age=14,batch_size=4,include_boxes=True)
        if next(it,None) is not None or [r['frame'] for r in scorer.trace_tracking]!=[r['frame'] for r in clip['tracking']]:
            raise ValueError('different clock')
        row=combine(dict(clip,evidence=trace['evidence']),inputs['semantic'],DualPolicy(**cfg['policy']))
        results[name]=dict(detections=sum(len(t['detections']) for t in scorer.trace_tracking),
             observations=len(trace['evidence']),metrics=score(dict(rows=[row]),[label])['graded'],
             red=[e for e in row['graded']['events'] if e['level']=='red'])
        write(out/(name+'.json'),dict(tracking=scorer.trace_tracking,evidence=trace['evidence'],graded=row['graded']))
        print(name,results[name],flush=True)
    write(out/'report.json',dict(diagnostic_only=True,code=sha(__file__),joint=sha('src/drone_rescue/inference/joint.py'),
          variable='weaker partial tile duplicate suppression',clip=10,**results))


if __name__=='__main__':main()
