"""Re-score frozen YOLO tracks with different TCN heads. Does not run the detector again."""
from dataclasses import asdict
from pathlib import Path
import argparse
import json
import sys
import torch
from itertools import groupby

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.run_frozen_cooperation import load_weights
from scripts.run_joint_video import file_sha256, read_manifest

from scripts.calibrate_graded import grade, fit
from scripts.historical_holdouts import identity
from drone_rescue.inference.cooperation import make_track_gate, pose_adjusted_risk, SignalGate, route_heads
from drone_rescue.temporal.tcn import load_tcn_checkpoint
from drone_rescue.evaluation.graded import Policy


def replay_heads(cache, model, temperature):
    # Match the live path: same device and same groups of simultaneous observations.
    device = next(model.parameters()).device
    x, mask = cache['features'].to(device), cache['mask'].to(device)
    output = []
    for _, group in groupby(cache['keys'],key=lambda pair:pair[0]):
        n = len(list(group))
        i = len(output)
        m = mask[i:i+n]
        logits, steps = model(x[i:i+n],m)
        last = steps[torch.arange(n,device=device),m.sum(1)-1]
        output.extend((torch.stack((logits,last),1)/temperature).softmax(-1)[:,:,1].cpu().tolist())
    return output


def rescore(row, cache, models, weight, threshold):
    raw = row['evidence']
    if cache['keys'] != [(r['frame'],r['track']) for r in raw]:
        raise ValueError('mismatched track sequence')
    if not raw:
        return []
    logits = [replay_heads(cache, model, meta['temperature']) for model,meta in models]
    gates, arms, predicted = {}, {}, []
    for item,s,a in zip(raw,*logits,strict=True):
        key = item['track']
        box = item['box']
        t = item['time']
        w,l = route_heads(box,s,a)
        if key not in gates:
            gates[key] = make_track_gate(threshold,weight)
            arms[key] = SignalGate()
        decision = gates[key].update(t,box,item['confidence'],w,l,verified=item['verified'])
        risk = pose_adjusted_risk(arms[key],t,item['raised'],decision,weight)
        predicted.append(dict(item,surface=s,aerial=a,window=w,latest=l,action=decision.action,
                              reason=decision.reason,risk=risk,reliability=decision.reliability))
    return predicted


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('config','report','cache','heads','manifest','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--weight',type=float,default=.85)
    p.add_argument('--device',default='cpu')
    p.add_argument('--legacy',action='store_true')
    p.add_argument('--check-parity',action='store_true')
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    base=json.loads(args.report.read_text())
    heads=json.loads(args.heads.read_text())
    manifest=file_sha256(args.manifest)
    if (file_sha256(args.config)!=base['config_sha256'] or manifest!=base['manifest_sha256']
            or manifest!=cfg['manifest_sha256'] or not cfg['cooperative'] or cfg['approach_gate']):
        raise ValueError('incompatible frozen evidence')
    weight=None if args.legacy else args.weight
    cfg['temporal_weight']=weight
    for key in ('temporal','aerial_temporal'):
        cfg[key]=heads[key]
    weights=load_weights(cfg)
    models=[load_tcn_checkpoint(weights[k],device=args.device) for k in ('temporal','aerial_temporal')]
    train=set()
    for (model,meta),view in zip(models,('surface','aerial'),strict=True):
        model.eval()
        if meta.get('branch')!=view or meta.get('feature_profile') not in ('local_flow_v1','local_flow_pose_app_v2','swin3d_r2p1d_ms_v1') or not meta.get('training_groups'):
            raise ValueError('missing model provenance')
        train.update(map(identity, meta['training_groups']))
    entries=read_manifest(args.manifest,graded=True)
    if train.intersection(identity(r['group']) for r in entries):
        raise ValueError('TCN training overlap')
    indices={(r['video_sha256'],r.get('start_frame',0)):i for i,r in enumerate(entries)}
    traces=base['video_traces']
    max_error=0.
    for split,rows in traces.items():
        for row in rows:
            key=(row['video_sha256'],row.get('start_frame',0))
            i=indices.pop(key)
            cache=torch.load(args.cache/f'{i:03}.pt',weights_only=True,map_location='cpu')
            if ((cache['video'],cache['start'])!=key or cache['config']!=base['config_sha256']
                    or cache['manifest']!=manifest or entries[i]['split']!=split):
                raise ValueError('wrong cache or split')
            new=rescore(row,cache,models,weight,cfg['confidence'])
            if args.check_parity:
                for old,pred in zip(row['evidence'],new,strict=True):
                    if old['reason']!=pred['reason']:
                        raise ValueError('gate mismatch')
                    max_error=max(max_error,abs(old['risk']-pred['risk']),abs(old['action']-pred['action']))
            if args.check_parity:
                from drone_rescue.evaluation.graded import transitions
                events=transitions(new,row['fps'],row['frame_count'],Policy(**base['policy']))['events']
                if events != row['graded']['events']:
                    raise ValueError('different alert transitions')
            row['evidence']=new
            row.pop('alerts',None)
            row.pop('scores',None)
    if indices or max_error>1e-4:
        raise ValueError(f'incomplete or inconsistent cache {max_error}')
    args.out.mkdir(parents=True,exist_ok=False)
    policy,count=fit(traces['val'])
    for name,choice in [('fixed',Policy(**cfg['graded'])),('calibrated',policy)]:
        metrics={split:grade(rows,choice) for split,rows in traces.items()}
        target=args.out/(name+'.json')
        target.write_text(json.dumps(dict(cfg,graded=asdict(choice)),indent=2))
        result=dict(traces=traces,policy=asdict(choice),config_sha256=file_sha256(target),
                    diagnostic_only=True,metrics=metrics,validation_trials=count if name=='calibrated' else 0,
                    source_report_sha256=file_sha256(args.report),temporal_weight=weight,
                    parity_max_error=max_error if args.check_parity else None)
        (args.out/(name+'_result.json')).write_text(json.dumps(result,allow_nan=False))
        print(name,[(split,[(m['hits'],m['false_alerts']) for m in levels.values()]) for split,levels in metrics.items()],flush=True)


if __name__=='__main__':
    main()
