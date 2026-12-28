"""Run independent branches, replay frozen observations or score blinded predictions."""
import argparse
from dataclasses import asdict
from pathlib import Path
import gc
import json
import math
import re
import torch

from dual_infer import digest, extract, inputs, read, sha, verify, O
from prepare_dual import components, canonical
from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, decide
from drone_rescue.inference.submersion import SubmersionPolicy
from drone_rescue.evaluation.graded import measure
from scripts.assess_graded import compare
from scripts.run_joint_video import validate_events

MODES=('motion','semantic','joint','replay','blind','evaluate')
KEYS=('video_sha256','start_frame','end_frame','fps','frame_count')
_HEX64=re.compile(r'^[0-9a-f]{64}$')


def _validate_hex64(value, name='hash'):
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise ValueError(f'invalid {name}: expected 64 lowercase hex characters')
    return value


def join(a,b,policy,context=True,v10_options=None):
    if a and b and any(a[k]!=b[k] for k in KEYS):
        raise ValueError('unsynchronized streams')
    row=a or b
    meta={k:row[k] for k in KEYS}
    left=a['evidence'] if a else []
    right=b['evidence'] if b else []
    kwargs={}
    if v10_options:
        cv_cfg=v10_options.get('cross_verify')
        if cv_cfg:
            kwargs['cross_verify']=CrossVerifyPolicy(**cv_cfg)
        subm_cfg=v10_options.get('submersion')
        if subm_cfg is not None:
            kwargs['submersion']=SubmersionPolicy(**subm_cfg) if isinstance(subm_cfg,dict) else (SubmersionPolicy() if subm_cfg else None)
        for flag in ('confinement_aware','water_adaptive','decouple_fast_review','passive_dual_confirm'):
            if flag in v10_options:
                kwargs[flag]=bool(v10_options[flag])
    if a and a.get('camera_shifts'):
        kwargs['camera_shifts'] = {int(k): (float(v[0]), float(v[1])) for k, v in a['camera_shifts'].items()}
    def decision(x,y,internal=False):
        return decide(associate(x,y),meta['fps'],meta['frame_count'],policy,
                      semantic_internal=internal,vessel_context=context,**kwargs)
    if a:
        meta['motion_result']=decision(left,[])
    if b:
        meta['semantic_result']=decision([],right,True)
    meta['graded']=decision(left,right) if b else meta['motion_result']
    return meta


def replay(cfg,data,context=True):
    if cfg.get('schema_version') not in (2,3,10) or cfg.get('architecture')!='independent_motion_video':
        raise ValueError('unsupported replay configuration')
    policy=DualPolicy(**cfg['policy'])
    v10_options=cfg.get('v10_options') if cfg.get('schema_version')==10 else None
    for branch,d in data.items():
        if d['weights']!=digest(cfg[branch]) or d['checksum']!=digest(d['rows']):
            raise ValueError('wrong or damaged branch')
    a=data.get('motion',{}).get('rows')
    b=data.get('semantic',{}).get('rows')
    if not (a or b) or a==[] or b==[]:
        raise ValueError('missing streams')
    n=len(a or b)
    return dict(config_sha256=digest(cfg),policy=asdict(policy),architecture=cfg['architecture'],
                schema_version=cfg['schema_version'],mode='joint' if a and b else 'motion' if a else 'semantic',
                diagnostic_only=True,rows=[join(x,y,policy,context,v10_options)
                for x,y in zip(a or [None]*n,b or [None]*n,strict=True)])


def sources(path,blind):
    rows=read(path)
    if not isinstance(rows,list) or not rows:
        raise ValueError('input video list required')
    bounds={}
    for r in rows:
        if set(r)-{'video','video_sha256','start_frame','end_frame'}:
            raise ValueError('inference manifest must be label-free')
        video=(path.parent/r['video']).resolve(strict=True)
        h=sha(video)
        if r.get('video_sha256',None if blind else h)!=h:
            raise ValueError('unknown source hash')
        start,stop=r.get('start_frame',0),r.get('end_frame')
        if type(start)!=int or start<0 or (stop is not None and (type(stop)!=int or stop<=start)):
            raise ValueError('invalid interval')
        for l,u in bounds.setdefault(h,[]):
            if start<u and l<(stop or math.inf):
                raise ValueError('overlapping intervals')
        bounds[h].append((start,stop or math.inf))
        r.update(video=str(video),video_sha256=h)
    return inputs(rows)


def labelled(result,labels):
    by_key={(r['video_sha256'],r.get('start_frame',0),r.get('end_frame')):r for r in labels}
    if len(by_key)!=len(labels):
        raise ValueError('duplicate labels')
    rows=[]
    for item in result['rows']:
        label=by_key.pop(tuple(item[k] for k in KEYS[:3]))
        n=item['frame_count']
        validate_events(label['events'],n,allow_concurrent=True)
        for (l,u),boxes in zip(label['events'],label.get('event_targets',[]),strict=True):
            if not boxes:
                raise ValueError('missing target')
            prev=l-1
            for f,(x,y,r,b) in boxes:
                if type(f)!=int or not prev<f<u or not (0<=x<r<=1 and 0<=y<b<=1):
                    raise ValueError('invalid target annotation')
                prev=f
        rows.append(dict(item,events=label['events'],event_targets=label.get('event_targets',[]),group=canonical(label['group'])))
    if by_key:
        raise ValueError('missing prediction')
    return rows


def metrics(rows):
    return {level:measure(rows,level) for level in ('yellow','red')}


def score(result,labels):
    rows=labelled(result,labels)
    return {k:metrics([dict(r,graded=r[k]) for r in rows]) for k in ('motion_result','semantic_result','graded')
            if k in rows[0]}


def check_blind(plan,items,cfg):
    # No labels in this file. External reviewer supplies the signed, immutable inventory.
    if plan.get('reviewed') is not True or plan['config']!=digest(cfg) or plan['inputs']!=digest(items):
        raise ValueError('freeze mismatch')
    if cfg.get('diagnostic_only') is not False:
        raise ValueError('diagnostic weights are barred from blind inference')
    from dual_freeze import registration,code_hash,prerequisites
    if plan['code']!=code_hash() or any(r.get('view')!='aerial' for r in plan['heldout']):
        raise ValueError('frozen code or domain mismatch')
    if sha(plan['review'])!=plan['review_sha256']:
        raise ValueError('changed preflight evidence')
    development=prerequisites(cfg,Path(plan['registry']),read(plan['review']))
    quota,training=registration(cfg,Path(plan['registry']),plan['heldout'],plan['counts'],development)
    if quota!=plan['quota'] or training!=plan['training']:
        raise ValueError('changed registry')
    if not plan['training'] or not plan['heldout'] or not _HEX64.fullmatch(str(plan.get('labels',''))):
        raise ValueError('missing lineage')
    if any(set(row) - {'source_sha256','parent_sha256','group','actor_session','session_id',
                       'duplicate_cluster','video_id','license_ok','seen','view'} for row in plan['heldout']):
        raise ValueError('heldout inventory must contain only source metadata')
    if (len({x['source_sha256'] for x in plan['heldout']})!=len(plan['heldout']) or
            set(x['source_sha256'] for x in plan['heldout'])!={x['video_sha256'] for x in items}):
        raise ValueError('test inventory mismatch')
    from scripts.historical_holdouts import protection
    history=protection(Path('outputs/joint'),[])
    if history['missing']:
        raise ValueError('incomplete history')
    prohibited={canonical(g) for g in history['blocked']['group']}
    hashes=set(history['blocked']['hash'])
    for row in [*plan['training'],*development]:
        if (canonical(row['group']) in prohibited or row['source_sha256'] in hashes
                or row.get('parent_sha256') in hashes):
            raise ValueError('historical evaluation exposure')
    for k in ('motion','semantic'):
        for name,path in verify(cfg,k).items():
            if name in ('temporal','aerial'):
                checkpoint=torch.load(path,map_location='cpu',weights_only=True)
                prohibited.update(map(canonical,checkpoint['training_groups']))
    for row in plan['heldout']:
        if (canonical(row['group']) in prohibited or row['source_sha256'] in hashes
                or row.get('parent_sha256') in hashes
                or row.get('seen') is not False or row.get('license_ok') is not True):
            raise ValueError('not a new licensed source')
    combined=components([dict(r,split='train') for r in plan['training']]+[dict(r,split='blind') for r in plan['heldout']])
    return {r['source_sha256']:r['canonical_group'] for r in combined if r['split']=='blind'}


def blockers(report):
    failed=set(report.get('comparison',{}).get('blockers',[]))
    if 'comparison' not in report:
        failed.add('missing_clean_baseline')
    if any(report['shortfall'].values()):
        failed.add('insufficient_independent_groups_events_or_background')
    m=report['metrics']['graded']
    if (m['yellow']['recall'] or 0)<.90:
        failed.add('yellow_recall')
    if (m['red']['recall'] or 0)<.75:
        failed.add('red_recall')
    if not m['red']['background_seconds'] or m['red']['false_per_minute']>1:
        failed.add('absolute_false_alert_budget')
    if report.get('diagnostic_only',True):
        failed.add('diagnostic_only')
    return sorted(failed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=MODES)
    p.add_argument('--config',type=Path,default=Path('configs/dual_v2.json'))
    for f in ('manifest','video','predictions','labels','seal','baseline'):
        p.add_argument('--'+f,type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=O)
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    if args.out.exists():
        p.error('use a new output path')
    cfg=read(args.config)
    if args.mode=='evaluate':
        if not (args.predictions and args.labels and args.seal):
            p.error('evaluation requires predictions, labels and seal')
        seal=read(args.seal)
        _validate_hex64(seal.get('labels'), 'seal labels hash')
        _validate_hex64(seal.get('predictions'), 'seal predictions hash')
        if sha(args.predictions)!=seal['predictions'] or sha(args.labels)!=seal['labels']:
            p.error('unsealed predictions or labels')
        pred=read(args.predictions)
        if pred['config_sha256']!=digest(cfg):
            p.error('wrong configuration')
        if args.baseline and sha(args.baseline)!=seal['baseline']:
            p.error('wrong baseline')
        if pred.get('mode')!='joint' or not pred['rows']:
            p.error('dual predictions required')
        opened_root=(O/'opened').resolve()
        marker=(opened_root/(seal['labels']+'.opened')).resolve()
        if marker.parent!=opened_root:
            p.error('invalid seal marker path')
        marker.parent.mkdir(parents=True,exist_ok=True)
        with marker.open('x') as f:
            f.write(seal['predictions'])
        labels=read(args.labels)
        if any(r.get('annotation_source')!='publisher' or r.get('roles_verified') is not True
               or not r['events'] and r.get('verified_negative') is not True for r in labels):
            p.error('publisher labels, verified roles and negatives required')
        for row in labels:
            row['group']=seal['groups'][row['video_sha256']]
        rows=labelled(pred,labels)
        formal=pred.get('lineage_verified') is True and not pred.get('diagnostic_only',True)
        report=dict(metrics=score(pred,labels),diagnostic_only=not formal)
        if args.baseline and any(r['events'] for r in rows):
            def pack(data):
                policy=data['policy']
                return dict(traces={'test':labelled(data,labels)},
                            policy=policy if 'confirm' in policy else {'confirm':policy['solo']},
                            **{k:data[k] for k in ('diagnostic_only','baseline','registry_sha256','frozen',
                                                 'reused_source','lineage_verified') if k in data})
            report['comparison']=compare(pack(read(args.baseline)),pack(pred),pred.get('quota',{}))
        red=report['metrics']['graded']['red']
        groups=len({r['group'] for r in rows if r['events']})
        report['shortfall']=dict(groups=max(0,10-groups),events=max(0,30-red['events']),
                                 seconds=max(0,18000-red['background_seconds']))
        report['by_group']={g:metrics([r for r in rows if r['group']==g]) for g in set(r['group'] for r in rows)}
        report['absolute_targets_met']=(not any(report['shortfall'].values()) and red['recall']>=.75
            and red['false_per_minute']<=1 and report['metrics']['graded']['yellow']['recall']>=.9)
        report['blockers']=blockers(report)
        report['formal_acceptance']=not report['blockers']
    elif args.mode=='replay':
        for k in ('motion','semantic'):
            verify(cfg,k)
        report=replay(cfg,{k:read(args.cache/(k+'.jsonl.cache')) for k in ('motion','semantic')})
    else:
        if args.labels or args.predictions or args.baseline:
            p.error('inference cannot read truth or other predictions')
        if args.mode=='blind' and (not args.manifest or not args.seal or args.video):
            p.error('blind requires sealed manifest')
        if bool(args.video)==bool(args.manifest):
            p.error('choose one video or manifest')
        items=sources(args.manifest,args.mode=='blind') if args.manifest else [
            dict(video=str(args.video.resolve()),video_sha256=sha(args.video),start_frame=0,end_frame=None)]
        if args.mode=='blind':
            plan=read(args.seal)
            _validate_hex64(plan.get('labels'), 'plan labels hash')
            groups=check_blind(plan,items,cfg)
            opened_root=(O/'opened').resolve()
            marker=(opened_root/(plan['labels']+'.opened')).resolve()
            if marker.parent!=opened_root:
                p.error('invalid plan marker path')
            if marker.exists():
                p.error('already opened, archive as regression')
        data={}
        for k in (('motion','semantic') if args.mode in ('joint','blind') else [args.mode]):
            d=extract(cfg,k,items,args.device)
            d.update(checksum=digest(d['rows']),weights=digest(cfg[k]))
            data[k]=d
            gc.collect()
            torch.cuda.empty_cache()
        report=replay(cfg,data)
        if args.mode in ('joint','blind'):
            from local_recheck import recheck
            recheck(report,items,cfg,args.device)
        if args.mode=='blind':
            report.update(frozen=True,reused_source=False,lineage_verified=True,diagnostic_only=False,
                          registry_sha256=plan['quota']['registry_sha256'],quota=plan['quota'],
                          baseline=plan['counts'],freeze_sha256=sha(args.seal))
        report['runtime']={k:{n:d[n] for n in ('seconds','peak_bytes')} for k,d in data.items()}
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open('x') as f:
        json.dump(report,f,allow_nan=False)
    if args.mode=='blind':
        with args.out.with_suffix('.seal.json').open('x') as f:
            json.dump(dict(predictions=sha(args.out),labels=plan['labels'],baseline=plan.get('baseline'),groups=groups),f)


if __name__=='__main__':
    main()
