"""V3 frozen evidence handoff. Truth is read only by the scoring process."""
from collections import defaultdict
from pathlib import Path
import gc
import json
import math
import re
import torch
from dual_infer import digest, extract, read, sha
from dual_freeze import prerequisites, registration
from run_dual import KEYS, labelled, metrics, sources, blockers, compare
from run_v3 import ROOT,O,CFG
from v3_infer import write,plain
from v3_decisions import combine,DualPolicy
from v3_select import verify_cards
from v3_split import load_approved

RULES=dict(iou=.30,seed=42,bootstrap=2000,confidence=.95,events=30,groups=10,seconds=18000)
ARMS={'B1':'motion_result','B2':'semantic_result','B3':'graded'}


def code():
    return digest({p.relative_to(ROOT).as_posix():sha(p) for name in ('scripts','src')
                   for p in sorted((ROOT/name).rglob('*.py'))})


def require(ok,reason):
    if not ok:raise ValueError(reason)


def intervals(rows):
    seen=defaultdict(list)
    for r in rows:
        h,l,u=(r[k] for k in KEYS[:3])
        require(re.fullmatch('[a-f0-9]{64}',h) and type(l)==type(u)==int and 0<=l<u
                and not any(l<b and a<u for a,b in seen[h]),'overlapping or invalid interval')
        seen[h].append((l,u))
    require(seen,'no intervals')
    return set(seen)


def runtime():
    import cv2
    import platform
    from importlib.metadata import version
    return dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
                torchvision=version('torchvision'),ultralytics=version('ultralytics'),opencv=cv2.__version__)


def truth(labels,groups):
    require(intervals(labels)==set(groups),'truth inventory mismatch')
    seen=set()
    for r in labels:
        require(r.get('annotation_source')=='publisher' and r.get('roles_verified') is True
                and r.get('background_verified') is True and not r.get('auto_proposal')
                and (r['events'] or r.get('verified_negative') is True),'publisher roles and verified background required')
        g=groups[r['video_sha256']]
        r['group']=g
        ids=r['event_ids']
        require(isinstance(ids,list) and len(ids)==len(r['events']),'missing publisher event IDs')
        for uid in ids:
            require(isinstance(uid,str) and uid.strip(),'blank event ID')
            key=(g,uid.strip().casefold())
            require(key not in seen,'repeated publisher event')
            seen.add(key)


def assessment(base,candidate,labels,quota=None):
    formal=quota is not None
    old,new=[labelled(x,labels) for x in (base,candidate)]
    require(old and len(old)==len(new),'empty or incomplete predictions')
    for a,b in zip(old,new,strict=True):
        require(all(a[k]==b[k] for k in KEYS) and type(a['fps']) in (int,float) and math.isfinite(a['fps'])
                and a['fps']>0 and a['frame_count']==a['end_frame']-a['start_frame'],'different prediction intervals')
    arms={'B0':old,**{name:[dict(r,graded=r[k]) for r in new] for name,k in ARMS.items()}}
    results={name:metrics(rows) for name,rows in arms.items()}
    groups=sorted({r['group'] for r in new})
    by_group={g:{name:metrics([r for r in rows if r['group']==g]) for name,rows in arms.items()} for g in groups}
    positive=len({r['group'] for r in new if r['events']})
    red=results['B3']['red']
    report=dict(diagnostic_only=not formal,rules=RULES,arms=results,by_group=by_group,
                metrics={'graded':results['B3']},positive_groups=positive,
                shortfall=dict(events=max(0,30-red.get('events',0)),groups=max(0,10-positive),
                               seconds=max(0,18000-red['background_seconds'])))
    # Compare raw transitions consistently across generations. Never silently score fewer alerts.
    if all('deliveries' in r['graded'] for r in new):
        report['delivered']=metrics([dict(r,graded=dict(r['graded'],events=r['graded']['deliveries'])) for r in new])
    if positive:
        def pack(data,rows):
            return dict(traces={'test':rows},policy={'confirm':data['policy'].get('confirm',data['policy'].get('solo'))},
                        **{k:data[k] for k in ('diagnostic_only','baseline','registry_sha256','frozen',
                            'reused_source','lineage_verified') if k in data})
        report['comparison']=compare(pack(base,old),pack(candidate,new),quota or {})
    failed=blockers(report)
    for k in ('duplicate','wrong_target'):
        if results['B3']['yellow'].get(k,0)>results['B0']['yellow'].get(k,0):
            failed.append('yellow_'+k)
    report.update(blockers=failed,blind_passed=not failed)
    return report


def rehearsal():
    from v3_decisions import replay
    base=read(O/'baseline/E14.json')
    inputs={'motion':O/'tracking/E19/motion.json','semantic':O/'tracking/E25_clock/semantic.json'}
    fingerprints={k:sha(p) for k,p in inputs.items()}
    require(fingerprints==read(O/'evaluation/E26/report.json')['checksum'],'changed historical streams')
    candidate=replay(read(CFG),{k:read(p) for k,p in inputs.items()})
    reference=read(O/'evaluation/E26/replay.json')
    require(len(base['rows'])==23,'missing historical intervals')
    for row,old in zip(candidate['rows'],reference['rows'],strict=True):
        for name in ARMS.values():
            for k in ('observations','events'):
                require(row[name][k]==old[name][k],'historical replay drift')
    labels=read(ROOT/'outputs/joint/maritime-waterborne-rescue-diagnostic.json')
    for r,l in zip(base['rows'],labels,strict=True):
        l['video_sha256']=r['video_sha256']
    report=assessment(base,candidate,labels)
    report.update(reference='E14 historical V2, not clean B0',candidate='E26 regression with current delivery merging',
                  independent_events=0,clips=len(labels),inputs=fingerprints,code=sha(__file__))
    return report


def check_candidate(cfg,selection,partition):
    from drone_rescue.inference.dual import grid
    require(cfg.get('diagnostic_only') is False and cfg.get('schema_version')==3
            and cfg['architecture']=='independent_motion_video' and cfg['strategy']=='tcn_primary_v3'
            and cfg['tracking']=='K5' and cfg['features']=='motion32_mask_v3' and cfg['sample_hz']==10,
            'need a clean V3 K5 candidate, not research weights')
    require(cfg['motion']['detector']['sha256']!=cfg['semantic']['detector']['sha256'],
            'independent detectors required')
    policy=DualPolicy(**cfg['policy'])
    require(policy in grid() and selection['selected'] and selection['selected']['policy']==cfg['policy']
            and selection['partition_sha256']==partition and len(selection['trials'])==162
            and selection['code']==sha(ROOT/'scripts/v3_select.py'),'unverified development selection')
    cov=selection['coverage']
    require(cov['positive_groups']>=10 and cov['events']>=30 and cov['background_seconds']>=7200
            and math.isfinite(cov['background_seconds']),'insufficient development')
    verify_cards(cfg,partition)
    old=read(CFG)
    for branch,names in [('motion',['temporal','aerial','detector']),('semantic',['temporal','detector'])]:
        for name in names:
            require(cfg[branch][name]['sha256']!=old[branch][name]['sha256'],'unchanged research weight')


def registry_rows(path,frozen,approved):
    from prepare_dual import canonical
    train={r['source_sha256']:r for r in frozen['sources'] if r['split']=='train'}
    ssl={(h,f) for h,r in train.items() for f in r.get('ssl_frames',[])}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        row=json.loads(line)
        h,f=row['source_sha256'],row['frame']
        require(h in train and canonical(row['group'])==canonical(train[h]['group']),'unregistered training source')
        if row['task']=='self_supervised':
            require((h,f) in ssl,'unallocated SSL frame')
        if row['task']=='supervised':
            ref=approved.get((h,str(row['track']),f))
            require(ref and not ref['masked'] and all(row[k]==ref[k] for k in ('label','role','view')),
                    'unverified supervised target')


def selection_digest(result):
    # Persisted matched_indices have string keys, whose lexicographic order differs at event 10.
    return digest(json.loads(json.dumps(result,default=plain,allow_nan=False)))


def preflight(manifest):
    from v3_select import run as reselect
    inventory_hash=sha(manifest)
    spec=read(manifest)
    keys={'split','registry','config','review','development','selection','videos','baseline_config','environment'}
    require(set(spec)==keys,'freeze inventory mismatch')
    paths={}
    for k,r in spec.items():
        require(set(r)=={'file','sha256'},'expected file reference')
        path=(manifest.parent/r['file']).resolve(strict=True)
        require(sha(path)==r['sha256'],'changed '+k)
        paths[k]=path
    require(read(paths['environment'])==runtime(),'dependency drift')
    cfg=read(paths['config'])
    split=read(paths['split'])
    review=read(paths['review'])
    reserve=review['blind_inventory']
    for key,value in [('events',30),('positive_groups',10),('background_seconds',18000)]:
        count=reserve[key]
        require(type(count) in (float,int) and math.isfinite(count) and count>=value
                and (key=='background_seconds' or type(count)==int),'blind inventory insufficient: '+key)
    require(reserve.get('publisher_only') is True and reserve.get('videos_sha256')==sha(paths['videos']),
            'unverified publisher inventory')
    partition=split['partition_sha256']
    selection=read(paths['selection'])
    check_candidate(cfg,selection,partition)
    approved=load_approved(paths['split'])
    registry_rows(paths['registry'],split,approved)
    require(selection_digest(reselect(paths['development'],paths['split']))==digest(selection),'development replay mismatch')
    dev_spec=read(paths['development'])
    original=read(paths['development'].parent/dev_spec['config']['file'])
    for key in ('motion','semantic','features','tracking','training_cards','architecture','strategy','sample_hz'):
        require(original[key]==cfg[key],'different selected candidate')
    dev=prerequisites(cfg,paths['registry'],review)
    hold=[r for r in split['sources'] if r['split']=='blind']
    require(all(r.get('view')=='aerial' and r.get('seen') is False for r in hold),'need unseen aerial sources')
    groups={r['source_sha256']:r['canonical_group'] for r in hold}
    require(len(set(groups.values()))>=reserve['positive_groups'],'inconsistent independent group count')
    require({r['source_sha256'] for r in dev}=={r['source_sha256'] for r in split['sources']
            if r['split']=='development'},'development lineage mismatch')
    quota,_=registration(dict(cfg,schema_version=2),paths['registry'],hold,review['baseline'],dev)
    for name,t in quota['tasks'].items():
        n=review['initial_verified'][name]
        require(type(n)==int and n>=0 and t['total']>=2*n,'doubling floor not met')
    semantic=review['semantic']
    require(all(type(semantic[k])==int and semantic[k]>=0 for k in ('baseline','initial','windows'))
            and semantic['windows']>=max(1324,3*semantic['baseline'],2*semantic['initial']),'video quota')
    for key in ('tracking_passed','source_balance_passed','independent_access_verified','automatic_labels_excluded'):
        require(review.get(key) is True,'missing evidence '+key)
    b0=read(paths['baseline_config'])
    require(b0['diagnostic_only'] is False and b0['partition_sha256']==partition and b0['frozen'] is True
            and b0['registry_sha256']==quota['registry_sha256'] and b0['lineage_verified'] is True
            and b0['weights'] and b0['policy'],'unverified B0')
    for w in b0['weights'].values():
        require(sha(paths['baseline_config'].parent/w['path'])==w['sha256'],'changed B0 weights')
    dev_base=read(paths['development'].parent/dev_spec['baseline']['file'])
    require(dev_base['config_sha256']==digest(b0),'B0 changed since development')
    items=sources(paths['videos'],True)
    require(intervals(items)==set(groups),'unregistered videos')
    for k,p in paths.items():require(sha(p)==spec[k]['sha256'],'preflight drift')
    require(sha(manifest)==inventory_hash,'changed preflight manifest')
    return dict(schema_version=3,code=code(),rules=RULES,config=cfg,baseline_config=digest(b0),environment=runtime(),
                baseline_policy=b0['policy'],inventory=spec,groups=groups,items=items,partition=partition,
                quota=quota,baseline=review['baseline'],manifest_sha256=inventory_hash)


def freeze(manifest,out):
    require(not out.exists(),'new freeze path required')
    seal=preflight(manifest)
    write(out,seal)
    return dict(freeze_sha256=sha(out),groups=len(set(seal['groups'].values())))


def pinned(path,expected):
    require(sha(path)==expected,'custody hash mismatch')
    obj=read(path)
    require(sha(path)==expected,'changed during read')
    return obj


def receipt(path,expected,phase,seal):
    r=pinned(path,expected)
    fields={'phase','audit_id','custodian','access_isolated','freeze','labels'}
    if phase=='score':fields.update(('prediction_index','baseline_predictions','inference_receipt'))
    require(set(r)==fields and r['phase']==phase and r['access_isolated'] is True
            and all(isinstance(r[k],str) and r[k].strip() for k in ('audit_id','custodian'))
            and re.fullmatch('[0-9a-f]{64}',r['labels']) and r['freeze']==sha(seal),'invalid custody record')
    return r


def predict(seal,record,pin,out,device):
    review=receipt(record,pin,'inference',seal)
    frozen=pinned(seal,review['freeze'])
    require(frozen['code']==code() and frozen['rules']==RULES and frozen['environment']==runtime(),'changed implementation')
    cfg=frozen['config']
    require(cfg['diagnostic_only'] is False and not out.exists(),'ineligible candidate or stale output')
    items=frozen['items']
    require(intervals(items)==set(frozen['groups']) and all(set(x)=={'video',*KEYS[:3]} for x in items),
            'wrong inputs')
    out.mkdir(parents=True,exist_ok=False)
    streams={}
    for k in ('motion','semantic'):
        for r in items:require(sha(r['video'])==r['video_sha256'],'changed video')
        stream=extract(dict(cfg,schema_version=2),k,items,device,stage=cfg['tracking'])
        write(out/(k+'.json'),stream)
        streams[k]=read(out/(k+'.json'))['rows']
        gc.collect()
        torch.cuda.empty_cache()
    policy=DualPolicy(**cfg['policy'])
    rows=[combine(a,b,policy) for a,b in zip(streams['motion'],streams['semantic'],strict=True)]
    for r in items:require(sha(r['video'])==r['video_sha256'],'video changed during inference')
    require(frozen['code']==code(),'code changed during inference')
    write(out/'joint.json',dict(rows=rows,policy=cfg['policy'],config_sha256=digest(cfg)))
    write(out/'index.json',dict(freeze=review['freeze'],receipt=pin,device=device,
          files={k:sha(out/(k+'.json')) for k in ('motion','semantic','joint')}))
    return dict(prediction_index=sha(out/'index.json'))


def open_once(folder,groups,receipt_hash,label_hash):
    folder.mkdir(parents=True,exist_ok=True)
    # A second export, reordered labels or partially reused recordings must not reopen this batch.
    keys=['source-'+k for k in groups]+['group-'+digest(g) for g in set(groups.values())]+['labels-'+label_hash]
    paths=[folder/(k+'.opened') for k in sorted(keys)]
    require(not any(p.exists() for p in paths),'previously opened source or labels')
    for path in paths:
        with path.open('x',encoding='ascii') as f:f.write(receipt_hash)


def validate_predictions(frozen,base,joint,streams):
    cfg=frozen['config']
    require(joint['config_sha256']==digest(cfg) and base['config_sha256']==frozen['baseline_config']
            and base['policy']==frozen['baseline_policy'] and joint['policy']==cfg['policy']
            and base['diagnostic_only'] is False and base['lineage_verified'] is True
            and base['reused_source'] is False and base['frozen'] is True
            and base['registry_sha256']==frozen['quota']['registry_sha256']
            and base['partition_sha256']==frozen['partition'] and base['baseline']==frozen['baseline'],
            'B0 or B3 provenance mismatch')
    policy=DualPolicy(**cfg['policy'])
    for item,b,r,a,v in zip(frozen['items'],base['rows'],joint['rows'],
                            streams['motion']['rows'],streams['semantic']['rows'],strict=True):
        require(all(item[k]==r[k] for k in KEYS[:3]) and all(b[k]==r[k] for k in KEYS)
                and r['end_frame']-r['start_frame']==r['frame_count'] and math.isfinite(r['fps']) and r['fps']>0,
                'prediction coverage mismatch')
        require(combine(a,v,policy)==r,'joint replay mismatch')
        for trace in (b['graded'],r['graded'],r['motion_result'],r['semantic_result']):
            obs=trace['observations']
            require(len({(o['frame'],o['track']) for o in obs})==len(obs),'duplicate target observation')
            for o in obs:
                x,y,u,w=o['box']
                require(0<=x<u<=1 and 0<=y<w<=1,'invalid observation box')
            for o in obs+trace['events']:
                require(type(o['frame'])==int and 0<=o['frame']<r['frame_count'],'out-of-range prediction')


def evaluate(seal,record,pin,first,index,baseline,labels,out):
    require(not out.exists(),'new scoring output required')
    authorization=receipt(record,pin,'score',seal)
    start=receipt(first,authorization['inference_receipt'],'inference',seal)
    require(all(start[k]==authorization[k] for k in ('custodian','labels','freeze')),'custody changed')
    frozen=pinned(seal,start['freeze'])
    require(frozen['code']==code() and frozen['rules']==RULES and frozen['environment']==runtime()
            and frozen['config']['diagnostic_only'] is False,
            'changed scoring rules or research configuration')
    idx=pinned(index,authorization['prediction_index'])
    require(idx['receipt']==authorization['inference_receipt'] and idx['freeze']==start['freeze'],'wrong prediction batch')
    streams={k:pinned(index.parent/(k+'.json'),idx['files'][k]) for k in ('motion','semantic','joint')}
    base=pinned(baseline,authorization['baseline_predictions'])
    joint=streams.pop('joint')
    validate_predictions(frozen,base,joint,streams)
    joint.update(baseline=frozen['baseline'],registry_sha256=frozen['quota']['registry_sha256'],
                 frozen=True,reused_source=False,lineage_verified=True,diagnostic_only=False)
    require(sha(labels)==start['labels'],'wrong truth file')
    open_once(O/'evaluation/opened',frozen['groups'],pin,start['labels'])
    truth_rows=pinned(labels,start['labels'])
    truth(truth_rows,frozen['groups'])
    result=assessment(base,joint,truth_rows,frozen['quota'])
    result.update(custody=pin,freeze=start['freeze'],prediction_index=authorization['prediction_index'],
                  disposition='passed' if result['blind_passed'] else 'regression_only')
    write(out,result)
    return dict(report=sha(out),passed=result['blind_passed'],blockers=result['blockers'])


def run(a):
    mode=a.mode
    out=a.out
    require(out and out.resolve().is_relative_to(O.resolve()) and not out.exists(),'new V3 output required')
    if mode=='freeze':return freeze(a.manifest,out)
    if getattr(a,'rehearsal',False):
        require(mode=='evaluate' and not any(getattr(a,k,None) for k in
            ('manifest','seal','labels','baseline','receipt','inference_receipt','receipt_sha256')),
            'rehearsal uses fixed historical files only')
        result=rehearsal()
        write(out,result)
        return dict(rehearsal=sha(out),blockers=result['blockers'])
    require(a.seal and a.receipt and a.receipt_sha256,'need freeze and externally pinned custody receipt')
    if mode=='blind':
        require(not any((a.labels,a.baseline,a.manifest,a.inference_receipt)),'blind cannot take truth or alternate inputs')
        return predict(a.seal,a.receipt,a.receipt_sha256,out,a.device)
    require(a.manifest and a.inference_receipt and a.baseline and a.labels,'need prediction index, receipts, B0 and truth')
    return evaluate(a.seal,a.receipt,a.receipt_sha256,a.inference_receipt,a.manifest,a.baseline,a.labels,out)
