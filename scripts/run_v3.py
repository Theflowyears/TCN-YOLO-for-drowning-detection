"""Research entry point. Run from the rewrite repository with .venv/Scripts/python.exe."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / 'outputs/experiments/dual_v3'
B = O / 'baseline'
CFG = ROOT / 'configs/dual_v3.json'
ROUTES = {'auto-review':'v3_auto_review','audit':'v3_registry', 'review-import':'v3_registry', 'review-export':'v3_registry',
          'discover':'v3_sources','acquire':'v3_sources','deduplicate':'v3_sources',
          'split':'v3_split','track-eval':'v3_track_eval'}
BLOCKED = {
    'train-detector':'D01 requires licensed, deduplicated detector partitions. Check reports/detector_audit.json. For the single-group pilot only, use train-detector --diagnostic-mob.',
    'train-semantic':'S01 requires signed behavior intervals and B-only features with held-out predictions',
    'select':'Need frozen clean B0 and independent development data (10 positive groups, 30 events, 7200 background seconds). No search on regression.',
    'freeze':'E33 requires validated clean B0/B1/B2/B3 and an independent development report',
    'blind':'Research configuration is ineligible. Need E33, independent custody and publisher-only annotations',
    'evaluate':'Missing frozen blind predictions and external custody receipt. No truth opened'}
MODES = ('snapshot','status','motion','semantic','joint','replay','ablate','pair',
         'pretrain','train-motion','package',*ROUTES,*BLOCKED)


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def floor(clean, audited, minimum):
    if min(clean,audited,minimum)<0:
        raise ValueError('invalid quota')
    return max(3*clean,2*audited,minimum)


def snapshot():
    hashes=read(B/'SHA256.json')
    if not hashes:
        raise ValueError('missing V2 snapshot')
    for p,h in hashes.items():
        if sha(B/p)!=h:
            raise ValueError('snapshot mismatch '+p)
    return dict(verified=len(hashes),manifest_sha256=sha(B/'SHA256.json'))


def extra_progress(folder,catalog):
    # A partial file never counts as a decoded video, even if all bytes arrived.
    complete={}
    partial=0
    for item in catalog:
        uid=item['url'].split('/')[4]
        part=folder/(uid+'.part')
        meta=folder/(uid+'.json')
        if meta.exists():
            row=read(meta)
            video=folder/(uid+'.mp4')
            if (row['url']!=item['url'] or row['status']!='pending_review'
                or not video.is_file() or video.stat().st_size!=row['bytes']):
                raise ValueError('inconsistent acquisition '+uid)
            complete[row['sha256']]=row
        elif part.exists():
            try:partial+=part.stat().st_size
            except FileNotFoundError:pass  # just renamed after full decoding
    return dict(catalog=len(catalog),decoded_unique=len(complete),partial_bytes=partial,
                supervised=0,blind=0,**{k:sum(r[k] for r in complete.values()) for k in ('bytes','frames','seconds')})


MOB_REPORTS = ('tracking/mob_person/report','paired/mob_person/report','tracking/mob_weak/report',
               'tracking/mob_resolution/report','reports/mob_shift','reports/mob_attribution','reports/mob_anchor')


def mob_files(root):
    audit = root/'reports/mob_audit.json'
    if not audit.exists():
        if any((root/(s+'.json')).exists() for s in MOB_REPORTS):
            raise ValueError('incomplete MOBDrone audit')
        return
    evidence = read(audit)['evidence']
    if set(evidence) != {s+'.json' for s in MOB_REPORTS}:
        raise ValueError('incomplete MOBDrone evidence')
    for name, expected in evidence.items():
        path = root/name
        if sha(path) != expected:
            raise ValueError('changed MOBDrone report '+name)
        yield path
    yield audit
    report = root/'evaluation/F3_anchor/report.json'
    parity = root/'reports/anchor_parity.json'
    if report.exists() or parity.exists():
        check = read(parity)
        if (check['report'] != sha(report) or check['input'] != read(report)['checksum']
                or check['input'] != sha(root/'tracking/F3_anchor/motion.json')
                or check['clips'] != 23 or check['observations'] <= 0
                or any(len(check['errors'][k]) != 2 or not all(0 <= e <= 1e-4 for e in check['errors'][k])
                       for k in ('surface','aerial'))):
            raise ValueError('anchored motion parity failed')
        yield report
        yield parity
        yield report.with_name('replay.json')
        red = report.with_name('red_path.json')
        if red.exists():
            path = read(red)
            if path['source'] != check['input'] or path['replay'] != sha(report.with_name('replay.json')):
                raise ValueError('changed anchor replay')
            yield red


def detector_comparison(data):
    """Compare exactly the same deployment tiling and observation budget."""
    result={}
    for model in ('yolo26m','yolov8m'):
        a,b=(data['scores'][model+'_'+k]['tiled640'] for k in ('current','after'))
        if not a['truth'] or a['truth']!=b['truth']:
            raise ValueError('unpaired detector comparison')
        for row in (a,b):
            if sum(row['states'].values())!=7 or row['raw']['frames']!=112:
                raise ValueError('incomplete detector comparison')
        delta={k:b[k]-a[k] for k in ('hits','unmatched','idsw','fragments')}
        delta['paired']=b['states'].get('paired',0)-a['states'].get('paired',0)
        failures=[k for k in delta if (delta[k]<0 if k in ('hits','paired') else delta[k]>0)]
        result[model]=dict(delta=delta,regressions=failures,diagnostic_only=True,selected=False)
    return result


def status():
    result=dict(diagnostic_only=True, quotas_pending_baseline=True,
                minimum=dict(detector=16000,supervised=14400,ssl=125478,semantic=1324),
                detector_provisional=65403,blind_needed=dict(events=30,positive_groups=10,background_seconds=18000),
                formal_blockers=BLOCKED)
    geometry=O/'detector/mob_keyframes/geometry'
    if (geometry/'verified.json').exists():
        list(detector_geometry_files(O))
        result['detector_tiled640']=detector_comparison(read(geometry/'report.json'))
    for name in (*MOB_REPORTS,'reports/mob_audit','reports/anchor_parity','evaluation/F3_anchor/report',
                 'evaluation/F3_anchor/red_path','acquisition/rescue_surf/report','acquisition/rescue_surf/audit',
                 'tracking/mob_bridge/report','annotation/teacher/dense/progress','annotation/teacher/dense/windows',
                 'annotation/teacher/fixtures','tracking/swim2_retrack/report','annotation/teacher/dense/disposition',
                 'paired/mob_continuous/report','reports/continuous_audit','annotation/teacher/dense/lineage',
                 'reports/swim2_support','motion/UDDD_index/gap_transfer/report','motion/UDDD_index/gap_transfer/verified',
                 'pretraining/rescue_surf/report','acquisition/rescue_surf/comparison','reports/support_clock',
                 'acquisition/swimmer_masks/audit','pretraining/E23h/verified','motion/UDDD_index/disjoint_transfer/report',
                 'pretraining/rescue_surf_medium/report','pretraining/rescue_surf_medium/person_review/report',
                 'pretraining/rescue_surf_medium/person_review/inventory',
                 'pretraining/rescue_surf_medium/person_review/concurrent',
                 'acquisition/rescue_pool/report','acquisition/rescue_pool/audit',
                 'pretraining/rescue_pool/report','registry/status','registry/identity_summary','pretraining/candidate_report',
                 'acquisition/sea/report','tracking/development_candidates','evaluation/E19',
                 'pretraining/mob/candidate_report','reports/detector_audit','acquisition/dvids/report',
                 'detector/mob_keyframes/report',
                 'reports/E23d_transfer','evaluation/E25_clock/report','motion/UDDD_index/inventory','motion/UDDD_index/summary',
                 'reports/motion_order_fixed','reports/drownai_sample','acquisition/dvids_extra/report','pretraining/dvids_extra/report',
                 'pretraining/dvids_extra/water_summary','pretraining/E23e/summary','pretraining/E23e/audit',
                 'evaluation/E26/report','evaluation/E27/scored',
                 'evaluation/E26/red_path','evaluation/K7_seam/red_path','evaluation/seams/small',
                 'pretraining/dvids_extra/verified_inventory',
                 'acquisition/rescue_next/verified_inventory','pretraining/rescue_next/report',
                 'motion/UDDD_index/controls/report',
                 'acquisition/dvids_overlap/report',
                 'reports/water_inventory',
                 'reports/overlap_folds','pretraining/E23g/summary',
                 'pretraining/E23g/audit','motion/UDDD_index/screened/report',
                 'pretraining/dvids_new/report','pretraining/dvids_new/composition','pretraining/E23c/summary',
                 *(f'pretraining/{e}/{s}/report' for e in ('E23c','E23d') for s in (42,123,2026)),
                 'acquisition/sea/similarity','acquisition/sea/upstream_verified','evaluation/E28',
                 *(f'pretraining/E23b/{s}/report' for s in (42,123,2026))):
        path=O/(name+'.json')
        if path.is_file():
            row=read(path)
            if name=='pretraining/rescue_surf_medium/person_review/concurrent':
                row['current']=(row['source']==sha(path.with_name('report.json')) and
                                row['code']==sha(ROOT/'scripts/v3_surf_concurrent.py'))
                for arm in ('old','new'):
                    row[arm]={k:sum(t[arm][k] for t in row['rows']) for k in ('windows','unique_frames','concurrent_frames')}
            if name=='acquisition/swimmer_masks/audit':
                row['current']=row.get('code')==sha(ROOT/'scripts/v3_mask_audit.py')
            if name=='pretraining/rescue_surf_medium/person_review/report':
                row['current']=(row['source']==sha(path.parent.parent/'report.json') and
                                row['code']==sha(ROOT/'scripts/v3_surf_person.py'))
            if name=='pretraining/rescue_surf_medium/person_review/inventory':
                row['current']=(row['source']==sha(path.with_name('report.json')) and
                                row['pretraining']==sha(O/'pretraining/E23h/summary.json') and
                                row['code']==sha(ROOT/'scripts/v3_surf_inventory.py'))
            for key in ('files','code','folds','tasks','source_counts','rows','checks','trials'):
                row.pop(key,None)
            if name=='evaluation/E25_clock/report':row=row['changes']
            if name=='evaluation/E26/report':row=row['counts']
            if name=='reports/swim2_support':
                row['current']=row['source']==sha(O/'tracking/swim2_retrack/report.json')
            if name=='motion/UDDD_index/gap_transfer/report':
                row['scores']={t['seed']:t['scores'] for t in read(path)['trials']}
            if name=='annotation/teacher/dense/disposition':
                fingerprint=row['inputs']
                trace=O/'tracking/swim2_retrack/report.json'
                clips=read(trace)['rows'] if trace.exists() else []
                row['current']=(fingerprint['windows.json']==sha(path.with_name('windows.json'))
                    and fingerprint['progress.json']==sha(path.with_name('progress.json'))
                    and fingerprint['fixtures.json']==sha(path.parent.parent/'fixtures.json')
                    and fingerprint['context.json']==sha(path.parent.parent/'context.json')
                    and len(clips)==len(row['joint_fixture_overlap'])
                    and all(fingerprint.get(r['source'])==r['checksums']['joint'] for r in clips))
            if name=='tracking/swim2_retrack/report':
                records=read(path)['rows']
                row.update(stable=sum(r['stable'] for r in records),verified=sum(r['verified'] for r in records),
                           below_center=sum(r['below_center'] for r in records))
            if name=='annotation/teacher/fixtures':
                row['current']=(row['baseline']==sha(path.with_name('automatic.json')) and
                                row['wide']==sha(path.with_name('context.json')) and
                                row['registry']==sha(O/'registry/registry.sqlite') and
                                row['windows_index']==sha(O/'registry/windows.jsonl'))
            if name in ('acquisition/rescue_surf/audit','acquisition/rescue_pool/audit'):
                row['match_offsets']=len(row.pop('matches'))
                row['current']=row['manifest']==sha(path.with_name('manifest.json'))
                if row['current']:
                    candidates=set(row['candidates'])
                    media=[m for m in read(path.with_name('manifest.json'))
                           if m['status']=='pending_review' and m['url'].split('/')[4] in candidates]
                    row['candidate_frames']=sum(m['frames'] for m in media)
                    row['candidate_seconds']=sum(m['seconds'] for m in media)
            if name in MOB_REPORTS:
                for field in ('arms','scores'):
                    for arm in row.get(field,{}).values():
                        arm.pop('rows',None)
            if name=='evaluation/F3_anchor/report':
                row=dict(before=row['before']['graded'],after=row['after']['graded'],
                         selected=row['selected'],tracking_changed=row['tracking_changed'])
            if name.endswith('/red_path'):row.pop('red',None)
            if name=='evaluation/E27/scored':row=dict(row['counts'],same_hits_and_delays=row['same_hits_and_delays'])
            if name=='evaluation/E19':row=row['graded']
            if name=='pretraining/dvids_extra/water_summary':
                row['caught_up']=row['source']==sha(O/'pretraining/dvids_extra/report.json')
            if name=='tracking/development_candidates':row=row['missing']
            result[name]=row
    mot=O/'tracking/sea_mot'
    media=O/'acquisition/sea_mot'
    if (media/'train.json').exists():
        progress=read(mot/'progress.json') if (mot/'progress.json').exists() else {}
        result['sea_mot']=dict(diagnostic_only=True,approved_frames=0,blind=0,
            downloaded=sum(1 for _ in (media/'frames').glob('*.jpg')),
            evaluated=progress.get('evaluated',0),expected=progress.get('expected'),
            days=progress.get('days'),totals=progress.get('totals'),
            verified=(mot/'verified.json').exists() and (mot/'report.json').exists()
                     and read(mot/'verified.json')['source']==sha(mot/'report.json'),
            overlap=read(media/'overlap.json')['totals'] if (media/'overlap.json').exists() else None)
        for name in ('stages','eligible'):
            path=mot/name/'progress.json'
            if path.exists():
                row=read(path)
                result['sea_mot'][name]=dict(evaluated=row['evaluated'],scores=row['scores'])
        if (mot/'exposure.json').exists():
            exposure=read(mot/'exposure.json')
            result['sea_mot']['remaining_videos']={k:len(v['videos']) for k,v in exposure['groups'].items() if isinstance(v,dict)}
            resolution=mot/'resolution960'
            if (resolution/'verified.json').exists():
                verified=read(resolution/'verified.json')
                if (verified['exposure']!=sha(mot/'exposure.json') or verified['source']!=sha(resolution/'progress.json')):
                    raise ValueError('changed resolution evidence')
                result['sea_mot']['resolution']=exposure['groups']['all']['resolution']
    for batch in ('rescue_surf','rescue_pool'):
        directory=O/'pretraining/concurrent'/batch
        audit=O/'acquisition'/batch/'audit.json'
        if not directory.exists() or not audit.exists():
            continue
        expected=['756327','693268'] if batch=='rescue_surf' else read(audit)['candidates']
        clips={uid:read(directory/(uid+'.json')) for uid in expected if (directory/(uid+'.json')).is_file()}
        context=directory/'water/report.json'
        water=read(context)['rows'] if context.exists() else []
        parity=0
        for uid,clip in clips.items():
            evidence=directory/'parity'/(uid+'.json')
            if evidence.exists():
                check=read(evidence)
                if (check['key']['input']!=clip['digest'] or check['exact_windows']!=clip['old']['windows']
                        or check['key']['code']!=sha(ROOT/'scripts/v3_concurrent_parity.py')
                        or check['key']['original']!=sha(ROOT/'scripts/v3_dvids_motion.py')):
                    raise ValueError('stale parity report')
                parity+=1
        if any(r['uid'] not in clips or clips[r['uid']]['digest']!=r['input'] for r in water):
            raise ValueError('concurrent context mismatch')
        result['concurrent/'+batch]=dict(expected=len(expected),extracted=len(clips),screened=len(water),parity=parity,
            approved_frames=0,blind=0,diagnostic_only=True,
            arms={arm:dict(windows=sum(r[arm]['windows'] for r in clips.values()),
                           unique_frames=sum(r[arm]['unique_frames'] for r in clips.values()),
                           water_frames=sum(r[arm]['unique_water_frames'] for r in water),
                           concurrent_water_frames=sum(r[arm]['concurrent_water_frames'] for r in water))
                  for arm in ('old','new')})
    evidence=O/'pretraining/concurrent/rescue_pool/person_cuda/report.json'
    if evidence.exists():
        result['pool_person']=read(evidence)['totals']
    trial=O/'pretraining/E23i/verified.json'
    if trial.exists():
        result['pool_ssl']={k:v for k,v in read(trial).items() if k!='files'}
    transfer=O/'motion/UDDD_index/pool_transfer/report.json'
    if transfer.exists():
        result['pool_transfer']=read(transfer)['means']
    history=O/'pretraining/E23j/verified.json'
    if history.exists():
        result['history_ssl']={k:v for k,v in read(history).items() if k!='files'}
    swim=O/'acquisition/malta/domain/lineage.json'
    if swim.exists():
        result['swim2_domain']={k:{n:v for n,v in row.items() if n!='swim2'}
                                 for k,row in read(swim)['results'].items()}
    for name in ('pixel_size','vertical'):
        report=O/'evaluation/location_probe'/(name+'.json')
        if report.exists():
            result[name]={k:v for k,v in read(report).items() if k not in ('rows','clips')}
    ablation=O/'motion/UDDD_index/size_ablation/report.json'
    if ablation.exists():
        r=read(ablation)
        result['size_ablation']=dict(complete=r['complete'],windows=r['windows'],selected=r['selected'],
             trials=[{k:t[k] for k in ('seed','delta','passed','sensitivity')} for t in r['trials']])
    review=O/'annotation/teacher/automatic.json'
    for batch in ('surf','pool'):
        manifest=O/f'acquisition/rescue_{batch}/manifest.json'
        if not manifest.exists():
            continue
        queue=read(manifest)
        valid=[r for r in queue if r['status']=='pending_review']
        result[batch+'_download']=dict(attempted=len(queue),downloaded=len(valid),
            catalog=len(read(ROOT/f'scripts/v3_rescue_next_{batch}.json')),
            frames=sum(r['frames'] for r in valid),bytes=sum(r['bytes'] for r in valid),
            seconds=sum(r['seconds'] for r in valid),approved_frames=0,blind=0)
    progress=result.get('annotation/teacher/dense/windows')
    if progress is not None:
        progress['current']=progress['inputs']==sha(review.parent/'dense/progress.json')
    extra=O/'acquisition/dvids_extra'
    if extra.is_dir():
        result['extra_progress']=extra_progress(extra,read(ROOT/'scripts/v3_dvids_extra.json'))
    if review.is_file():
        result['auto_review']=read(review)['counts']
    triage=O/'annotation/role_contact/triage.json'
    if triage.is_file():
        from v3_role_gate import REVIEW_SHA
        result['role_triage']=dict(current_snapshot=sha(triage)==REVIEW_SHA,
                                   counts=read(triage)['counts'],approved_frames=0)
    view=O/'tracking/crane/before_tracking/review.json'
    if view.is_file():
        result['view_filter']={k:read(view)[k] for k in ('decision','diagnostic_only','selected')}
    context=review.with_name('context.json')
    if context.is_file():
        report=read(context)
        result['context_review']={k:report[k] for k in ('counts','paired')}
    archives=O/'acquisition/kaggle/report.json'
    if archives.is_file():
        result['candidate_archives']=read(archives)
    return result


def call(script,*args):
    subprocess.run([sys.executable,str(ROOT/'scripts'/(script+'.py')),*map(str,args)],check=True)


def screened_files(root):
    """Optional research weights are always bound to the corresponding audit."""
    summary=root/'pretraining/E23g/summary.json'
    if not summary.exists():
        return
    audit=summary.with_name('audit.json')
    report=root/'motion/UDDD_index/screened/report.json'
    if not audit.exists() or not report.exists():
        raise ValueError('finish v3_screened_transfer before packaging the expanded research candidate')
    digest=sha(summary)
    result=read(report)
    if (read(audit)['source']!=digest or result['parent']!=digest or
            read(audit)['verified']!=30 or not result['diagnostic_only']):
        raise ValueError('stale screened transfer evidence')
    trials=read(summary)['trials']
    downstream={(t['seed'],t['arm']):t['folds'] for t in result['trials']}
    if ([t['seed'] for t in trials]!=[42,123,2026] or len(result['trials'])!=6 or
            set(downstream)!={(s,a) for s in (42,123,2026) for a in ('E23f','E23g')}):
        raise ValueError('incomplete screened experiment')
    yield audit
    yield report
    for trial in trials:
        seed=trial['seed']
        for arm in ('E23f','E23g'):
            folds=downstream[seed,arm]
            if len(folds)!=5 or len(trial['folds'])!=5:
                raise ValueError('missing screened fold')
            for i,fold in enumerate(folds):
                initial=trial['folds'][i][arm]
                encoder=root/'pretraining'/arm/str(seed)/f'fold{i}.pth'
                model=report.parent/f'{seed}_{arm}_{i}.pt'
                if (initial['fold']!=i or fold['fold']!=i or sha(encoder)!=initial['checksum']
                    or fold['initial']!=initial['checksum'] or sha(model)!=fold['checksum']):
                    raise ValueError('changed screened weights')
                yield encoder
                yield model


def reviewed_files(root):
    teacher=root/'annotation/teacher'
    dense=teacher/'dense'
    if not (dense/'lineage.json').exists():
        return
    lineage=read(dense/'lineage.json')
    ledger=read(dense/'disposition.json')
    windows=read(dense/'windows.json')
    if (not ledger['complete'] or not windows['complete'] or lineage['checks']!=30
            or lineage['registry_overlap'] or lineage['geometry_overlap']
            or lineage['index']!=sha(dense/'windows.json')
            or lineage['summary']!=sha(root/'pretraining/E23g/summary.json')
            or windows['inputs']!=sha(dense/'report.json')
            or ledger['windows']!=windows['total'] or ledger['tracks']!=297):
        raise ValueError('incomplete dense audit')
    for name in ('fixtures.json','context.json','dense/windows.json','dense/progress.json'):
        path=teacher/name
        if ledger['inputs'][path.name]!=sha(path):
            raise ValueError('changed review evidence')
        yield path
    for name in ('report.json','disposition.json','lineage.json'):
        yield dense/name
    for h,value in read(dense/'report.json')['files'].items():
        if len(h)!=64 or any(c not in '0123456789abcdef' for c in h) or sha(dense/(h+'.json'))!=value:
            raise ValueError('invalid review record')
        yield dense/(h+'.json')
    swim=root/'tracking/swim2_retrack'
    if (swim/'report.json').exists():
        clips=read(swim/'report.json')['rows']
        if len(clips)!=len(ledger['joint_fixture_overlap']):
            raise ValueError('rerun auto-review --disposition for new SWIM2 clips')
        yield swim/'report.json'
        for row in clips:
            h=row['source']
            if h not in ledger['joint_fixture_overlap'] or ledger['inputs'][h]!=sha(swim/h/'joint.json'):
                raise ValueError('changed SWIM2 replay')
            yield swim/h/'joint.json'


def gap_files(root):
    folder=root/'motion/UDDD_index/gap_transfer'
    if not folder.exists():
        return
    audit=folder/'verified.json'
    report=folder/'report.json'
    data=read(audit)
    expected={f'{mode}_{seed}_{i}.pt' for seed in (42,123,2026)
              for mode in ('original','augmented') for i in range(5)}
    if (data['report']!=sha(report) or set(data['files'])!=expected or
            sha(folder/'inputs.pt')!=read(report)['cache'] or not data['diagnostic_only']):
        raise ValueError('incomplete diagnostic transfer')
    for name in sorted(expected):
        if sha(folder/name)!=data['files'][name]:
            raise ValueError('changed gap transfer checkpoint')
        yield folder/name
    yield report
    yield audit


def disjoint_files(root):
    pre=root/'pretraining/E23h'
    if not (pre/'verified.json').exists():
        return
    summary=pre/'summary.json'
    audit=read(pre/'verified.json')
    if (audit['report']!=sha(summary) or read(summary)['plan']!=sha(pre/'plan.json')
            or audit['code']!=sha(ROOT/'scripts/v3_disjoint_verify.py') or audit['verified']!=15
            or not audit['diagnostic_only'] or audit['approved_frames'] or audit['blind']):
        raise ValueError('unverified E23h')
    yield from [summary,pre/'verified.json',pre/'plan.json']
    for seed in (42,123,2026):
        for i in range(5):
            name=f'{seed}/fold{i}.pth'
            if sha(pre/name)!=audit['files'][name]:
                raise ValueError('changed E23h encoder')
            yield pre/name
    folder=root/'motion/UDDD_index/disjoint_transfer'
    report=folder/'report.json'
    if not report.exists():
        return
    data=read(report)
    if (data['parent']!=sha(pre/'verified.json') or data['code']!=sha(ROOT/'scripts/v3_disjoint_transfer.py')
            or data['control']!=sha(folder.parent/'gap_transfer/verified.json')
            or not data['diagnostic_only'] or data['approved_frames'] or data['blind']
            or [t['seed'] for t in data['trials']]!=[42,123,2026]):
        raise ValueError('invalid E23h transfer')
    yield report
    first=folder/'first_run.json'
    if first.exists():
        for name,h in read(first)['files'].items():
            if data['trials'][0]['files'].get(name)!=h:
                raise ValueError('changed first-run transfer')
        yield first
    for t in data['trials']:
        for i in range(5):
            name=f"transfer_{t['seed']}_{i}.pt"
            if sha(folder/name)!=t['files'][name]:
                raise ValueError('changed E23h transfer')
            yield folder/name


def surf_files(root):
    folder=root/'pretraining/rescue_surf_medium'
    review=folder/'person_review'
    inventory=review/'inventory.json'
    if not inventory.exists():
        return
    for path,script,parent,key in (
        (inventory,'v3_surf_inventory',review/'report.json','source'),
        (review/'report.json','v3_surf_person',folder/'report.json','source'),
        (folder/'report.json','v3_surf_medium',folder.parent/'rescue_surf/report.json','control')):
        row=read(path)
        if (row[key]!=sha(parent) or row['code']!=sha(ROOT/'scripts'/(script+'.py'))
                or not row['diagnostic_only'] or row['approved_frames'] or row['blind']):
            raise ValueError('stale surf evidence '+script)
        yield path
    if (read(inventory)['pretraining']!=sha(root/'pretraining/E23h/summary.json')
            or read(folder/'report.json')['audit']!=sha(root/'acquisition/rescue_surf/audit.json')):
        raise ValueError('changed surf or pretraining inputs')
    yield folder.parent/'rescue_surf/report.json'
    replay=review/'concurrent.json'
    if replay.exists():
        data=read(replay)
        if data['source']!=sha(review/'report.json') or data['code']!=sha(ROOT/'scripts/v3_surf_concurrent.py'):
            raise ValueError('changed concurrent replay')
        yield replay
    for row in read(review/'report.json')['rows']:
        if not row['uid'].isdigit():raise ValueError('bad recording id')
        cache=review/(row['uid']+'.json')
        if sha(cache)!=row['cache']:raise ValueError('changed localization review')
        yield cache


def concurrent_files(root,batch='rescue_surf'):
    folder=root/'pretraining/concurrent'/batch
    report=folder/'water/report.json'
    if not report.exists():
        return
    data=read(report)
    audit=root/'acquisition'/batch/'audit.json'
    expected=['693268','756327'] if batch=='rescue_surf' else sorted(read(audit)['candidates'])
    if (data['code']!=sha(ROOT/'scripts/v3_concurrent_water.py') or
            sorted(r['uid'] for r in data['rows'])!=expected or
            not data['diagnostic_only'] or data['approved_frames'] or data['blind']):
        raise ValueError('incomplete concurrent water screening')
    yield report
    for r in data['rows']:
        uid=r['uid']
        clip=folder/(uid+'.json')
        context=folder/'water'/(uid+'.json')
        parity=folder/'parity'/(uid+'.json')
        replay=read(parity)
        meta=read(clip)
        if (meta['digest']!=sha(folder/(uid+'.pt')) or r['input']!=meta['digest']
                or r['cache']!=sha(context) or replay['key']['input']!=r['input']
                or replay['exact_windows']!=meta['old']['windows']
                or replay['key']['code']!=sha(ROOT/'scripts/v3_concurrent_parity.py')
                or replay['key']['original']!=sha(ROOT/'scripts/v3_dvids_motion.py')
                or meta['key']['code'][0]!=sha(ROOT/'scripts/v3_concurrent_extract.py')
                or meta['key']['audit']!=sha(audit)):
            raise ValueError('concurrent evidence mismatch')
        yield from (clip,context,parity)


def pool_files(root):
    folder=root/'pretraining/concurrent/rescue_pool'
    report=folder/'person_cuda/report.json'
    experiment=root/'pretraining/E23i'
    verified=experiment/'verified.json'
    if not report.exists():
        if verified.exists():raise ValueError('missing pool review')
        return
    context=folder/'water/report.json'
    data=read(report)
    if (data['context']!=sha(context) or data['code']!=sha(ROOT/'scripts/v3_concurrent_person.py')
            or data['approved_frames'] or data['blind'] or not data['diagnostic_only']
            or [r['uid'] for r in data['rows']]!=[r['uid'] for r in read(context)['rows']]):
        raise ValueError('invalid pool review')
    for row in data['rows']:
        if sha(report.parent/(row['uid']+'.json'))!=row['cache']:
            raise ValueError('changed pool person cache')
    yield report
    if not verified.exists():return
    plan=experiment/'plan.json'
    summary=experiment/'summary.json'
    info=read(verified)
    trials=read(summary)['trials']
    seeds=[42,123,2026] if trials[0]['passed'] else [42]
    if (info['summary']!=sha(summary) or read(summary)['plan']!=sha(plan)
            or not info['diagnostic_only'] or info['blind'] or info['approved_frames']
            or [t['seed'] for t in trials]!=seeds or info['verified']!=5*len(seeds)
            or any(sha(p)!=h for p,h in read(plan)['code'].items())):
        raise ValueError('invalid E23i report')
    yield from (verified,plan,summary)
    for trial in trials:
        if [r['fold'] for r in trial['folds']]!=list(range(5)):
            raise ValueError('incomplete pool trial')
        for r in trial['folds']:
            name=f"{trial['seed']}/fold{r['fold']}.pth"
            path=experiment/name
            if (sha(path)!=info['files'][name] or info['files'][name]!=r['checksum']
                    or sha(path.with_suffix('.pt'))!=r['input_sha256']):
                raise ValueError('changed pool encoder')
            yield path
    transfer=root/'motion/UDDD_index/pool_transfer/report.json'
    if transfer.exists():
        result=read(transfer)
        if (not info['accepted_for_transfer'] or result['parent']!=sha(verified)
                or result['control']!=sha(transfer.parent.parent/'disjoint_transfer/report.json')
                or result['code']!=sha(ROOT/'scripts/v3_pool_transfer.py')
                or result['blind'] or result['approved_frames'] or not result['diagnostic_only']
                or [r['seed'] for r in result['trials']]!=[42,123,2026]):
            raise ValueError('invalid pool transfer')
        yield transfer
        for trial in result['trials']:
            for i in range(5):
                model=transfer.parent/f"transfer_{trial['seed']}_{i}.pt"
                if sha(model)!=trial['files'][model.name]:
                    raise ValueError('changed transfer weights')
                yield model


def domain_files(root):
    directory=root/'acquisition/malta/domain'
    lineage=directory/'lineage.json'
    if lineage.exists():
        meta=read(lineage)
        report=directory/'report.json'
        data=read(report)
        if (meta['domain']!=sha(report) or meta['code']!=sha(ROOT/'scripts/v3_swim2_lineage.py')
                or meta['fixtures']!=sha(root/'annotation/teacher/fixtures.json')
                or data['code']!=sha(ROOT/'scripts/v3_swim2_domain.py')
                or not meta['diagnostic_only'] or meta['approved_frames'] or meta['blind']
                or len({r['source'] for r in data['rows']})!=data['unique']):
            raise ValueError('SWIM2 lineage changed')
        for view in ('surface','aerial'):
            if meta['results'][view]['input_sha256']!=sha(root.parent/'dual_v2'/(view+'.pt')):
                raise ValueError('changed historical tensors')
        for row in data['rows']:
            if len(row['source'])!=64 or not row['source'].isalnum():raise ValueError('invalid source')
            path=directory/(row['source']+'.json')
            if row['evidence']!=sha(path):raise ValueError('domain scores changed')
            yield path
        yield from (lineage,report)
    for name in ('vertical','pixel_size'):
        path=root/'evaluation/location_probe'/(name+'.json')
        if not path.exists():continue
        data=read(path)
        if (data['code']!=sha(ROOT/'scripts/v3_location_probe.py') or data['config']!=sha(CFG)
                or data['cache']!=sha(root/'tracking/E19/motion.json') or data['selected']
                or not data['diagnostic_only'] or data['approved_frames'] or data['blind']
                or not all(0<=data['error'][k]<=1e-4 for k in ('surface','aerial'))):
            raise ValueError('motion probe mismatch')
        yield path


def detector_geometry_files(root):
    base=root/'detector/mob_keyframes'
    folder=base/'geometry'
    record=folder/'report.json'
    if not record.exists():return
    data=read(record)
    plan=read(folder/'plan.json')
    audit=read(folder/'verified.json')
    if (audit['source']!=sha(record) or audit['code']!=sha(ROOT/'scripts/v3_detector_trace.py')
            or data['plan']!=sha(folder/'plan.json') or plan['cfg']!=sha(CFG)
            or plan['parent']!=sha(base/'tracking/report.json') or plan['detectors']!=sha(base/'report.json')
            or plan['code']!=sha(ROOT/'scripts/v3_detector_geometry.py')
            or any(sha(ROOT/k)!=v for k,v in plan['deps'].items())
            or data['selected'] or any(not r['diagnostic_only'] or r['approved_frames'] or r['blind']
                                       for r in (data,plan,audit))):
        raise ValueError('unverified detector geometry')
    clips={c['clip'] for c in read(base/'tracking/report.json')['clips']}
    expected={n+'_'+a for n in ('yolo26m','yolov8m') for a in ('before','after','current')}
    if (len(clips)!=7 or set(data['scores'])!=expected
            or set(data['files'])!={f'{m}_{c}.json' for m in expected for c in clips}):
        raise ValueError('incomplete geometry comparison')
    modes=set()
    for name,scores in data['scores'].items():
        arms={'full640','merged640','tiled640'}
        if not name.endswith('_current'):arms.update(('full768','merged768'))
        if set(scores)!=arms:raise ValueError('missing detector configuration')
        modes.update(name+'_'+s for s in scores)
    if set(audit['modes'])!=modes or any(sum(m['counts'].values())!=112 for m in audit['modes'].values()):
        raise ValueError('incomplete assignment traces')
    for name,h in data['files'].items():
        p=folder/name
        if p.name!=name or sha(p)!=h:raise ValueError('changed geometry predictions')
        yield p
    yield from (record,folder/'plan.json',folder/'verified.json')


def detector_pilot_files(root):
    folder=root/'detector/mob_keyframes'
    path=folder/'report.json'
    if not path.exists():return
    report=read(path)
    manifest=folder/'manifest.json'
    plan=folder/'plan.json'
    config=read(plan)
    inputs=read(manifest)
    if (report['plan']!=sha(plan) or config['manifest']!=sha(manifest)
            or config['code']!=sha(ROOT/'scripts/v3_detector_head.py')
            or inputs['key'][2]!=sha(ROOT/'scripts/v3_detector_frames.py')
            or report['counts']!=inputs['counts'] or config['epochs']!=3
            or set(report['results'])!={'yolo26m','yolov8m'}
            or any(not v['diagnostic_only'] or v['approved_frames'] or v['blind']
                   for v in (inputs,config,report))):
        raise ValueError('invalid MOB detector evidence')
    yield from (manifest,plan,path)
    overlap=folder/'similarity.json'
    if overlap.exists():
        evidence=read(overlap)
        if (evidence['code']!=sha(ROOT/'scripts/v3_detector_overlap.py')
                or evidence['manifest']!=sha(manifest)
                or evidence['reference']!=sha(root/'acquisition/sea_mot/reference.json')):
            raise ValueError('changed MOB similarity evidence')
        yield overlap
        exposure=folder/'exposure.json'
        if exposure.exists():
            if (read(exposure)['similarity']!=sha(overlap)
                    or read(exposure)['code']!=sha(ROOT/'scripts/v3_detector_exposure.py')):
                raise ValueError('changed keyframe exposure')
            yield exposure
    o2m=folder/'o2m'
    if (o2m/'report.json').exists():
        config2=read(o2m/'plan.json')
        trial=read(o2m/'report.json')
        if (config2['code']!=sha(ROOT/'scripts/v3_detector_o2m.py') or config2['source']!=sha(plan)
                or trial['plan']!=sha(o2m/'plan.json') or not trial['diagnostic_only']):
            raise ValueError('changed YOLO26 branch comparison')
        for arm in ('before','after'):
            res=trial['results'][arm]
            p=o2m/(arm+'.json')
            if (res['source']!=sha(folder/'yolo26m'/p.name) or res['predictions']!=sha(p)
                    or res['weights']!=sha(p.with_suffix('.pt'))):
                raise ValueError('changed O2M output')
            yield p
        yield from (o2m/'plan.json',o2m/'report.json')
    follow=folder/'tracking/report.json'
    if follow.exists():
        trace=read(follow)
        recipe=follow.with_name('plan.json')
        setup=read(recipe)
        if (setup['parent']!=sha(plan) or setup['code']!=sha(ROOT/'scripts/v3_detector_follow.py')
                or trace['plan']!=sha(recipe) or not trace['diagnostic_only'] or trace['approved_frames']
                or trace['blind'] or any(sha(ROOT/k)!=v for k,v in setup['deps'].items())):
            raise ValueError('changed detector tracking inputs')
        yield from (recipe,follow)
        attribution=follow.with_name('attribution.json')
        if attribution.exists():
            analysis=read(attribution)
            if (analysis['source']!=sha(follow)
                    or analysis['code']!=sha(ROOT/'scripts/v3_detector_transitions.py')):
                raise ValueError('changed track attribution')
            yield attribution
    for name,result in report['results'].items():
        directory=folder/name
        prev=None
        if len(result['history'])!=3:raise ValueError('incomplete detector training')
        for i,row in enumerate(result['history']):
            receipt=directory/f'epoch_{i}.json'
            key=dict(plan=report['plan'],previous=prev,epoch=i)
            prev=row['sha256']
            if (read(receipt)!=dict(key=key,digest=prev) or prev!=sha(receipt.with_suffix('.pt'))
                    or any(row[k]!=v for k,v in key.items())):
                raise ValueError('invalid detector checkpoint')
            yield receipt
        weights=directory/'diagnostic.pt'
        for arm,expected in [('before',config['weights'][name]),('after',sha(weights))]:
            data=directory/(arm+'.json')
            score=result['arms'][arm]
            if (score['sha256']!=sha(data) or score['weights']!=expected
                    or read(data)['params']!=dict(plan=report['plan'],weights=expected)):
                raise ValueError('changed detector predictions')
            yield data
        yield weights


def semantic_index_files(root):
    folder=root/'semantic/UDDD_index'
    path=folder/'report.json'
    if not path.exists():return
    plan=read(folder/'plan.json')
    report=read(path)
    expected={f'{arm}_{i}.pt' for arm in ('static','sequence') for i in range(5)}
    if (plan['cache']!=sha(folder/'crops.pt') or plan['code']!=sha(ROOT/'scripts/v3_semantic_fit.py')
            or plan['linear']!=sha(ROOT/'scripts/train_video_clip_head.py')
            or plan['fusion']!=sha(ROOT/'src/drone_rescue/inference/dual.py')
            or plan['split']!=sha(ROOT/'scripts/v3_underwater_probe.py')
            or plan['control']!=sha(root/'motion/UDDD_index/gap_transfer/verified.json')
            or not plan['diagnostic_only'] or plan['approved_frames'] or plan['blind']
            or not report['diagnostic_only'] or report['plan']!=sha(folder/'plan.json')
            or report['predictions']!=sha(folder/'predictions.json') or set(report['files'])!=expected
            or [t['seed'] for t in report['trials']]!=[42,123,2026]):
        raise ValueError('unverified semantic comparison')
    for name in sorted(expected):
        if sha(folder/name)!=report['files'][name]:raise ValueError('changed semantic head')
        yield folder/name
    yield from (path,folder/'plan.json',folder/'predictions.json')


def size_files(root):
    folder=root/'motion/UDDD_index/size_ablation'
    path=folder/'report.json'
    if not path.exists():return
    report=read(path)
    plan=read(folder/'plan.json')
    base=folder.parent/'gap_transfer'
    if (report['plan']!=sha(folder/'plan.json') or plan['code']!=sha(ROOT/'scripts/v3_size_ablation.py')
            or plan['control']!=sha(base/'verified.json') or plan['cache']!=sha(base/'inputs.pt')
            or plan['probe']!=sha(root/'evaluation/location_probe/pixel_size.json')
            or not report['complete'] or report['selected'] or not report['diagnostic_only']
            or report['approved_frames'] or report['blind']
            or [r['seed'] for r in report['trials']]!=([42,123,2026] if report['trials'][0]['passed'] else [42])):
        raise ValueError('changed size ablation')
    yield from (path,folder/'plan.json')
    for row in report['trials']:
        for i in range(5):
            name=f"removed_{row['seed']}_{i}.pt"
            if row['files'][name]!=sha(folder/name):raise ValueError('changed ablation checkpoint')
            yield folder/name


def history_files(root):
    folder=root/'pretraining/E23j'
    verified=folder/'verified.json'
    if not verified.exists():return
    evidence=read(verified)
    report=folder/'summary.json'
    plan=folder/'plan.json'
    context=folder/'context.json'
    if (evidence['summary']!=sha(report) or read(report)['plan']!=sha(plan)
            or read(plan)['context']!=sha(context)
            or read(plan)['parent']!=sha(folder.parent/'E23i/summary.json')
            or evidence['code']!=sha(ROOT/'scripts/v3_ssl_history_verify.py')
            or read(plan)['code']!=sha(ROOT/'scripts/v3_ssl_history.py')
            or read(context)['code']!=sha(ROOT/'scripts/v3_ssl_context.py')
            or not evidence['diagnostic_only'] or evidence['approved_frames'] or evidence['blind']
            or evidence['verified'] not in (5,15) or len(evidence['files'])!=evidence['verified']):
        raise ValueError('changed history experiment')
    yield from (verified,report,plan,context)
    for seed in ([42] if evidence['verified']==5 else [42,123,2026]):
        for i in range(5):
            name=f'{seed}/fold{i}.pth'
            if sha(folder/name)!=evidence['files'][name]:raise ValueError('changed history encoder')
            yield folder/name


def proposal_files(root):
    base=root/'tracking/sea_mot'
    folder=base/'concentric'
    path=folder/'report.json'
    if not path.exists():return
    control=read(path)
    config=read(folder/'plan.json')
    manifest=root/'acquisition/sea_mot/pilot.json'
    inputs=dict(manifest=manifest,base=base/'report.json',large=base/'resolution960/progress.json',
        tracker=ROOT/'src/drone_rescue/tracking/v3.py',code=ROOT/'scripts/v3_mot_concentric.py',
        evaluate=ROOT/'scripts/v3_mot_tracking.py',metrics=ROOT/'scripts/v3_track_eval.py')
    if any(config[k]!=sha(p) for k,p in inputs.items()):
        raise ValueError('changed proposal evidence')
    clips=[str(c['video']) for c in read(manifest)['clips']]
    expected={f'{s}_{b}' for s in ('640','960') for b in ('motion','semantic')}
    for arm in expected:
        size,branch=arm.split('_')
        files=control['scores'][arm]['files']
        if set(files)!={f'{size}_{uid}_{branch}.json' for uid in clips}:
            raise ValueError('incomplete proposal replay')
        for name,digest in files.items():
            if sha(folder/name)!=digest:raise ValueError('changed proposal replay')
            yield folder/name
    for d in (folder,folder/'mean'):
        report=read(d/'report.json')
        plan=read(d/'plan.json')
        if (not report['diagnostic_only'] or report['approved_frames'] or report['blind']
                or report['plan']!=sha(d/'plan.json') or set(report['scores'])!=expected
                or (d!=folder and (plan['code']!=sha(ROOT/'scripts/v3_mot_mean.py')
                    or plan['parent']!=sha(path)))):
            raise ValueError('invalid proposal experiment')
        yield d/'report.json'
        yield d/'plan.json'


def mot_files(root):
    folder=root/'tracking/sea_mot'
    verified=folder/'verified.json'
    if not verified.exists():
        return
    media=root/'acquisition/sea_mot'
    report=folder/'report.json'
    overlap=media/'overlap.json'
    meta=read(report)
    if (read(verified)['source']!=sha(report) or read(verified)['code']!=sha(ROOT/'scripts/v3_mot_verify.py')
            or meta['source']!=sha(media/'train.json') or meta['manifest']!=sha(media/'pilot.json')
            or read(overlap)['source']!=meta['manifest'] or read(overlap)['reference']!=sha(media/'reference.json')
            or not meta['diagnostic_only'] or meta['approved_frames'] or meta['blind']
            or meta['evaluated']!=meta['expected'] or len(meta['clips'])!=meta['expected']):
        raise ValueError('invalid MOT diagnostic evidence')
    yield from (report,verified,overlap)
    exposure=folder/'exposure.json'
    if exposure.exists():
        audit=read(exposure)
        if (audit['source']!=sha(report) or audit['overlap']!=sha(overlap)
                or audit['code']!=sha(ROOT/'scripts/v3_mot_exposure.py')):
            raise ValueError('changed exposure analysis')
        yield exposure
        resolution=folder/'resolution960'
        if 'resolution_source' in audit['groups']:
            evidence=read(resolution/'verified.json')
            if (evidence['exposure']!=sha(exposure) or evidence['source']!=sha(resolution/'progress.json')
                    or evidence['code']!=sha(ROOT/'scripts/v3_mot_resolution_verify.py')
                    or evidence['verified']!=2*meta['expected']):
                raise ValueError('unverified resolution analysis')
            yield resolution/'verified.json'
            yield resolution/'progress.json'
    for uid,clip in meta['clips'].items():
        if not uid.isdigit():raise ValueError('invalid MOT video id')
        for branch in ('motion','semantic'):
            p=folder/f'{uid}_{branch}.json'
            if clip['arms'][branch]['digest']!=sha(p):raise ValueError('changed detections')
    for name in ('stages','eligible'):
        path=folder/name/'progress.json'
        if not path.exists():continue
        data=read(path)
        if data['evaluated']!=meta['expected']:continue
        if data['code']!=sha(ROOT/'scripts'/f'v3_mot_{name}.py'):
            raise ValueError('stale tracker diagnostic')
        yield path


def verify_batch_reports(root):
    for rel,script in [('acquisition/swimmer_masks/audit','v3_mask_audit'),
                       ('acquisition/rescue_surf/comparison','v3_surf_compare'),
                       ('reports/support_clock','v3_support_clock')]:
        path=root/(rel+'.json')
        if not path.exists():
            continue
        data=read(path)
        if data.get('code')!=sha(ROOT/'scripts'/(script+'.py')):
            raise ValueError('stale report '+rel)
        if script=='v3_mask_audit':
            archive=path.parent/'mohamedemad711_swimmersegmnetationv2/v1.zip'
            if (data['status']!='quarantine' or data['approved_frames'] or data['blind']
                    or data['archive']!=sha(archive)):
                raise ValueError('invalid swimmer quarantine')
        if script=='v3_surf_compare' and data['source']!=sha(path.with_name('audit.json')):
            raise ValueError('stale comparison')
        if script=='v3_support_clock':
            if (data['selected'] or data['config']!=sha(CFG)
                    or data['regression']['inputs']!=read(root/'evaluation/E26/report.json')['checksum']
                    or {k:v['inputs'] for k,v in data['swim'].items()}!=
                       {r['source']:{k:r['checksums'][k] for k in ('motion','semantic')}
                        for r in read(root/'tracking/swim2_retrack/report.json')['rows']}):
                raise ValueError('invalid support clock control')


def package(out):
    verify_batch_reports(O)
    info=snapshot()
    rollback=B/'snapshot/outputs/experiments/dual_v2/bundle'
    if not (rollback/'SHA256.json').exists():
        raise ValueError('incomplete V2 bundle')
    files=[ROOT/'pyproject.toml',ROOT/'requirements-rescue-cu126.txt',ROOT/'scripts/v3_dvids_catalog.json']
    files.append(ROOT/'scripts/v3_dvids_extra.json')
    files.extend((ROOT/'scripts').glob('v3_rescue_next*.json'))
    for folder in ('src','scripts','tests','web-ui','docs'):
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in
                     {'.py','.html','.js','.css','.cjs','.md'} and 'node_modules' not in p.parts and 'audit-1215' not in p.name)
    entries={str(p.relative_to(ROOT).as_posix()):p for p in files}
    crane=O/'tracking/crane'
    if (crane/'report.json').exists():
        report=read(crane/'report.json')
        source=read(crane/'source.json')
        if (report['code']!=sha(ROOT/'scripts/v3_crane_audit.py') or
            report['source']!=sha(crane/'source.json') or report['config']!=sha(CFG) or
            source['code']!=sha(ROOT/'scripts/v3_crane_source.py') or
            report['regression']['inputs']!=read(O/'evaluation/E26/report.json')['checksum'] or
            not report['diagnostic_only'] or report['selected'] or report['approved_frames'] or report['blind']):
            raise ValueError('changed crane audit')
        for k in ('raw','contrast'):
            if sha(crane/(k+'.json'))!=report[k]['files']['result']:
                raise ValueError('changed crane replay')
        for name in ('report','source','raw','contrast'):
            p=crane/(name+'.json')
            entries[p.relative_to(ROOT).as_posix()]=p
    from v3_pair_evidence import evidence as pair_evidence
    from v3_role_gate import files as role_files
    from v3_view_evidence import files as view_files
    for artifact in [*pair_evidence(),*role_files(),*view_files()]:
        p=artifact.resolve()
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in screened_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in mob_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in reviewed_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in gap_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in disjoint_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in surf_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in concurrent_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in concurrent_files(O,'rescue_pool'):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in pool_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in history_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in domain_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in size_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in semantic_index_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in detector_pilot_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in detector_geometry_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    audit_path=O/'acquisition/lifeguard/audit.json'
    if audit_path.exists():
        from v3_lifeguard import audit
        if read(audit_path)!=audit(audit_path.with_name('source.zip')):
            raise ValueError('Lifeguard audit changed')
        entries[audit_path.relative_to(ROOT).as_posix()]=audit_path
    ids=ROOT/'scripts/v3_pool_exposure.json'
    entries[ids.relative_to(ROOT).as_posix()]=ids
    linkage=O/'acquisition/hydro_knight/report.json'
    if linkage.exists():
        from v3_pool_link import audit as pool_audit
        if read(linkage)!=pool_audit():raise ValueError('changed pool source audit')
        entries[linkage.relative_to(ROOT).as_posix()]=linkage
    export=O/'reports/ai_drone_v6.json'
    if export.exists():
        data=read(export)
        if (data['code']!=sha(ROOT/'scripts/v3_drone_export.py') or
                data['manifest']!=sha(O.parent/'dual_v2/unique_train.txt') or
                any(row['manifest']!=sha(O.parent/'joint_1216/detection_v8'/(name+'_val.txt'))
                    for name,row in data['validation'].items())):
            raise ValueError('AI Drone audit inputs changed')
        entries[export.relative_to(ROOT).as_posix()]=export
    sample=O/'reports/mot_pool_sample.json'
    if sample.exists():
        entries[sample.relative_to(ROOT).as_posix()]=sample
    for p in mot_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    for p in proposal_files(O):
        entries[p.relative_to(ROOT).as_posix()]=p
    rehearsal=O/'evaluation/paired_regression_checked.json'
    if rehearsal.exists():
        info_check=read(rehearsal)
        if (info_check['code']!=sha(ROOT/'scripts/v3_blind.py') or info_check['clips']!=23
                or info_check['inputs']!=read(O/'evaluation/E26/report.json')['checksum']
                or info_check['blind_passed'] or not info_check['diagnostic_only'] or info_check['independent_events']):
            raise ValueError('invalid rehearsal evidence')
        entries[rehearsal.relative_to(ROOT).as_posix()]=rehearsal
    for name,parent in (('continuous_audit','paired/mob_continuous/report.json'),
                        ('swim2_support','tracking/swim2_retrack/report.json')):
        audit=O/'reports'/(name+'.json')
        if not audit.exists():
            continue
        evidence=read(audit)
        if evidence.get('input',evidence.get('source'))!=sha(O/parent):
            raise ValueError('stale '+name)
        for p in (audit,O/parent):
            entries[p.relative_to(ROOT).as_posix()]=p
    if (O/'reports/continuous_audit.json').exists():
        bridge=O/'tracking/mob_bridge/report.json'
        if read(O/'paired/mob_continuous/report.json')['control']!=sha(bridge):
            raise ValueError('changed K9 control')
        entries[bridge.relative_to(ROOT).as_posix()]=bridge
    for batch in ('surf','pool'):
        folder=O/'acquisition'/('rescue_'+batch)
        if (folder/'audit.json').exists():
            audit=read(folder/'audit.json')
            if (audit['manifest']!=sha(folder/'manifest.json') or audit['attempted']!=audit['catalog']
                or audit['reference']!=sha(O/'acquisition/dvids_overlap/report.json')
                or (batch=='pool' and audit['surf_reference']!=sha(O/'acquisition/rescue_surf/audit.json'))):
                raise ValueError('stale or partial '+batch+' audit')
            for name in ('manifest.json','audit.json','report.json'):
                path=folder/name
                entries[path.relative_to(ROOT).as_posix()]=path
    for rel in ('acquisition/swimmer_masks/audit.json','acquisition/rescue_surf/comparison.json',
                'reports/support_clock.json','acquisition/kaggle/report.json','semantic/underwater/report.json',
                'reports/E23d_transfer.json','evaluation/E25_clock/report.json','evaluation/E25_clock/replay.json',
                'evaluation/E25_clock/difference.json','motion/UDDD_index/inventory.json','motion/UDDD_index/summary.json',
                'reports/motion_order_fixed.json','annotation/teacher/context.json',
                'acquisition/dvids_extra/report.json','acquisition/dvids_extra/manifest.json','pretraining/dvids_extra/report.json',
                'pretraining/dvids_extra/water_summary.json','pretraining/E23e/intake.json','pretraining/E23e/summary.json',
                'pretraining/E23e/audit.json','reports/drownai_sample.json',
                'evaluation/E26/report.json','evaluation/E27/scored.json',
                'evaluation/E26/red_path.json','evaluation/K7_seam/red_path.json','evaluation/K7_seam/report.json',
                'evaluation/seams/small.json','evaluation/seams/report.json',
                'pretraining/dvids_extra/verified_inventory.json',
                'acquisition/rescue_next/verified_inventory.json','pretraining/rescue_next/report.json',
                'motion/UDDD_index/controls/report.json',
                'acquisition/dvids_overlap/report.json',
                'reports/water_inventory.json',
                'reports/overlap_folds.json','pretraining/E23g/summary.json',
                'acquisition/dvids/report.json','acquisition/dvids/manifest.json',
                'acquisition/dvids/excluded.json','pretraining/dvids_new/report.json','pretraining/E23c/summary.json',
                'pretraining/dvids_new/context.json','pretraining/dvids_new/composition.json',
                'semantic/pool/report.json','semantic/pool/crosscheck.json'):
        path=O/rel
        if path.is_file():
            entries[path.relative_to(ROOT).as_posix()]=path
    folders=[O/'pretraining/E23b'/str(seed) for seed in (42,123,2026)]
    for experiment in ('E23c','E23d','E23e'):
        folders.extend(p.parent for p in sorted((O/'pretraining'/experiment).glob('*/report.json')))
    for folder in folders:
        report=folder/'report.json'
        info_model=read(report)
        if folder.parent.name=='E23e' and info_model['intake']!=sha(O/'pretraining/E23e/intake.json'):
            raise ValueError('changed screened additions')
        if folder.parent.name=='E23d' and info_model['context']!=sha(O/'pretraining/dvids_new/context.json'):
            raise ValueError('changed context screening')
        if folder.parent.name in ('E23c','E23d') and info_model['extract_report_sha256']!=sha(O/'pretraining/dvids_new/report.json'):
            raise ValueError('expanded model inventory changed')
        entries[report.relative_to(ROOT).as_posix()]=report
        for trial in info_model['folds']:
            weight=folder/f"fold{trial['fold']}.pth"
            if sha(weight)!=trial['checksum']:raise ValueError('changed diagnostic encoder')
            entries[weight.relative_to(ROOT).as_posix()]=weight
    entries.update({'rollback/'+p.relative_to(rollback).as_posix():p for p in rollback.rglob('*') if p.is_file()})
    config=read(CFG)
    portable=read(rollback/'configs/dual_v2_portable.json')
    for branch in ('motion','semantic'):
        for k,item in config[branch].items():
            if k=='backbones':
                for name,h in item.items():
                    if sha(rollback/'torch/hub/checkpoints'/name)!=h:raise ValueError('backbone changed')
                continue
            item['path']='rollback/'+portable[branch][k]['path']
            if sha(entries[item['path']])!=item['sha256']:
                raise ValueError('changed model')
    cfg_bytes=json.dumps(config,indent=2).encode()
    hashes={name:sha(p) for name,p in entries.items()}
    hashes['configs/dual_v3.json']=hashlib.sha256(cfg_bytes).hexdigest()
    with zipfile.ZipFile(out,'x',allowZip64=True) as z:
        for name,p in sorted(entries.items()):
            z.write(p,name)
        z.writestr('configs/dual_v3.json',cfg_bytes)
        z.writestr('V3_MANIFEST.json',json.dumps(dict(diagnostic_only=True,baseline=info,files=hashes),indent=2))
    with zipfile.ZipFile(out) as z:
        for name,h in hashes.items():
            with z.open(name) as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=h:raise ValueError('package mismatch '+name)
    return dict(package=str(out),files=len(hashes),sha256=sha(out))


def check_coverage(rows,approved):
    seen=set()
    for row in rows:
        for obs in row['observations']:
            key=(row['source_sha256'],str(row['track_id']),obs['frame'])
            if key in seen or key not in approved:
                raise ValueError('duplicate or unregistered prediction slot')
            seen.add(key)
    if len(seen)!=len(approved):
        raise ValueError(f'{len(approved)-len(seen)} missing slots. Include empty detections for missed targets.')


def train(a):
    import torch
    from v3_split import load_approved
    from v3_pair_stream import assemble
    if a.split:
        approved=load_approved(a.split)
    else:
        from v3_role_gate import automatic
        approved=automatic(a.branch)
    if not a.folds or not a.manifest:
        raise ValueError('requires --folds detectors.json --manifest predictions.jsonl')
    rows=list(map(json.loads,a.manifest.read_text(encoding='utf-8-sig').splitlines()))
    check_coverage(rows,approved)
    folds=read(a.folds)
    pack=assemble(rows,folds,approved)
    if not a.split:
        from v3_role_gate import REVIEW_SHA
        pack['role_review_sha256']=REVIEW_SHA
    pack.update(split_sha256=sha(a.split or O/'annotation/teacher/automatic.json'),
                label_source='signed' if a.split else 'automatic_weak',
                folds_sha256=sha(a.folds),predictions_sha256=sha(a.manifest),
                diagnostic_only=True)
    if a.mode=='pair':
        torch.save(pack,a.out)
        return
    selected=[i for i,v in enumerate(pack['views']) if v==a.branch]
    if len({pack['groups'][i] for i in selected})<7 or {int(pack['labels'][i]) for i in selected}!={0,1}:
        raise ValueError('require seven balanced sources and both classes')
    initial=['--no-initial']
    if getattr(a,'ssl_fold',None) is not None:
        from v3_split import protected
        from v3_transfer import verify
        sources=read(a.split)['sources'] if a.split else []
        weight,proof=verify(a.seed,a.ssl_fold,approved,sources,protected())
        pack['transfer']=proof
        initial=['--initial',weight]
    features=a.out.with_suffix('.inputs.pt')
    if features.exists():raise FileExistsError(features)
    torch.save(pack,features)
    base=read(O.parent/'dual_v2'/(a.branch+'.json'))
    params=[str(v) for key in ('epochs','layers','hidden_dim','pos_weight','weight_decay','label_smoothing','dropout')
            for v in ('--'+key.replace('_','-'),base[key])]
    call('train_paired_motion','--features',features,'--out',a.out,'--branch',a.branch,
         '--relative-kin-std' if a.branch=='surface' else '--relative-kin',
         *initial,'--no-perturb','--device',a.device,'--seed',a.seed,'--lr',base['learning_rate'],*params)
    result=read(a.out.with_suffix('.json'))
    if (result['initial_sha256']!=pack.get('transfer',{}).get('initial_sha256')
        or result['features_sha256']!=sha(features) or result['seed']!=a.seed
        or result['diagnostic_only'] is not True):
        raise ValueError('motion training provenance mismatch')


def run(a):
    if getattr(a,'rehearsal',False) and a.mode!='evaluate':
        raise ValueError('rehearsal only supports evaluate')
    if a.mode in ('freeze','blind','evaluate') and getattr(a,'out',None):
        if (getattr(a,'highres',False) or getattr(a,'ssl_fold',None) is not None or getattr(a,'split',None)
                or (a.mode=='freeze' and (not a.manifest or a.labels or a.receipt or a.seal or a.baseline))):
            raise ValueError('invalid frozen inputs or attempt to override candidate')
        from v3_blind import run as sealed
        return sealed(a)
    if getattr(a,'highres',False) and a.mode not in ('motion','semantic','joint'):
        raise ValueError('--highres requires motion, semantic or joint')
    if getattr(a,'ssl_fold',None) is not None and (a.mode!='train-motion' or a.branch!='surface'):
        raise ValueError('E23d initialization requires train-motion --branch surface')
    if a.mode=='select' and getattr(a,'manifest',None) and getattr(a,'split',None):
        from v3_select import run as select
        from v3_infer import write
        if not a.out or not a.out.resolve().is_relative_to(O.resolve()) or a.out.exists():
            raise ValueError('choose a new --out under outputs/experiments/dual_v3')
        result=select(a.manifest,a.split)
        write(a.out,result)
        return dict(selected=result['selected'],output=str(a.out))
    if a.mode in BLOCKED:raise ValueError(BLOCKED[a.mode])
    if a.mode=='snapshot':return snapshot()
    if a.mode=='status':return status()
    if a.mode=='pretrain':
        if a.branch!='surface' or a.device!='cpu' or a.out:
            raise ValueError('E23b uses surface CPU folds under pretraining/E23b. Aerial lacks independent sources.')
        if getattr(a,'water_only',False):return call('v3_ssl_water','--seed',a.seed)
        return call('v3_ssl_expand' if getattr(a,'expanded',False) else 'v3_ssl_folds','--seed',a.seed)
    if not a.out or not a.out.resolve().is_relative_to(O.resolve()) or a.out.exists():
        raise ValueError('choose a new --out under outputs/experiments/dual_v3')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.mode=='package':return package(a.out)
    if a.mode in ('pair','train-motion'):
        if a.out.with_suffix('.json').exists():raise ValueError('existing experiment metadata')
        return train(a)
    from v3_infer import infer,sources,write
    from v3_decisions import replay,historical,controls
    cfg=read(CFG)
    clocks=None
    if a.mode in ('motion','semantic','joint'):
        if not a.manifest:raise ValueError('need label-free --manifest')
        branches=('motion','semantic') if a.mode=='joint' else (a.mode,)
        if getattr(a,'highres',False):
            from v3_highres import infer
        from v3_video import checked_infer
        streams,clocks=checked_infer(infer,cfg,sources(a.manifest,False),a.out,branches,a.device)
    else:
        streams={k:read(a.cache/(k+'.json')) for k in ('motion','semantic')}
    from v3_highres import validate
    size=validate(streams)
    report=replay(cfg,streams)
    if a.mode=='replay':
        from v3_video import replay_clocks
        clocks=replay_clocks(a.cache,report['rows'])
    if clocks is not None:
        report['clocks']=clocks
    if size==960:
        report['detector_size']=size
        report['inference_code']=next(iter(streams.values()))['code']
    if a.mode=='ablate':
        metrics=historical(report)
        write(a.out/'historical.json',metrics)
        write(a.out/'controls.json',controls(cfg,streams))
    write(a.out/'result.json',report)
    return dict(rows=len(report['rows']),output=str(a.out),diagnostic_only=True)


def main():
    if Path.cwd()!=ROOT:raise ValueError('run from '+str(ROOT))
    if sys.argv[1:]==['acquire','--dvids-extra']:
        return call('v3_sources_dvids','--extra')
    if sys.argv[1:]==['freeze','--environment']:
        from v3_blind import runtime
        print(json.dumps(runtime(),indent=2))
        return
    if sys.argv[1:]==['acquire','--sea-mot']:
        if not (O/'acquisition/sea_mot/pilot.json').exists():
            call('v3_sea_mot')
            call('v3_mot_ranges')
            call('v3_mot_pilot')
        call('v3_mot_overlap','--references')
        return call('v3_mot_overlap')
    if sys.argv[1:]==['track-eval','--sea-mot']:
        if not (O/'acquisition/sea_mot/pilot.json').exists():
            raise ValueError('run acquire --sea-mot first')
        call('v3_mot_tracking')
        call('v3_mot_stages')
        call('v3_mot_eligible')
        call('v3_mot_verify')
        return call('v3_mot_exposure')
    if sys.argv[1:]==['audit','--sea-mot']:
        return call('v3_mot_exposure')
    if sys.argv[1:]==['track-eval','--sea-proposals']:
        call('v3_mot_concentric')
        return call('v3_mot_mean')
    if sys.argv[1:]==['track-eval','--sea-resolution']:
        call('v3_mot_resolution')
        return call('v3_mot_resolution_verify')
    if sys.argv[1:]==['audit','--pool-person']:
        return call('v3_concurrent_person','--pool')
    if sys.argv[1:]==['pretrain','--pool']:
        return call('v3_ssl_pool')
    if sys.argv[1:]==['pretrain','--history']:
        call('v3_ssl_context')
        call('v3_ssl_history')
        return call('v3_ssl_history_verify')
    if sys.argv[1:]==['audit','--ai-drone']:
        return call('v3_drone_export')
    if sys.argv[1:]==['audit','--lifeguard']:
        return call('v3_lifeguard')
    if sys.argv[1:]==['audit','--pool-link']:
        return call('v3_pool_link')
    if sys.argv[1:]==['acquire','--pool-link']:
        return call('v3_pool_fetch')
    if sys.argv[1:]==['audit','--swim2-domain']:
        call('v3_swim2_domain')
        return call('v3_swim2_lineage')
    if sys.argv[1:]==['audit','--motion-inputs']:
        call('v3_location_probe')
        return call('v3_location_probe','--pixel-size')
    if sys.argv[1:]==['train-detector','--diagnostic-mob']:
        return call('v3_detector_head')
    if sys.argv[1:]==['audit','--mob-detector']:
        call('v3_detector_overlap')
        return call('v3_detector_exposure')
    if sys.argv[1:]==['track-eval','--mob-geometry']:
        call('v3_detector_geometry')
        call('v3_detector_trace')
        list(detector_geometry_files(O))
        print(json.dumps(detector_comparison(read(O/'detector/mob_keyframes/geometry/report.json'))))
        return
    if sys.argv[1:]==['track-eval','--mob-detector']:
        call('v3_detector_follow')
        return call('v3_detector_transitions')
    if sys.argv[1:]==['audit','--mob-decoder']:
        return call('v3_detector_o2m')
    if sys.argv[1:]==['train-semantic','--diagnostic-index']:
        call('v3_semantic_index')
        return call('v3_semantic_fit')
    if sys.argv[1:]==['train-motion','--size-ablation']:
        return call('v3_size_ablation')
    if sys.argv[1:]==['train-motion','--pool-transfer']:
        return call('v3_pool_transfer')
    if sys.argv[1:]==['acquire','--pool']:
        call('v3_rescue_next','--pool')
        return call('v3_surf_audit','--pool','--audit-only')
    if sys.argv[1:]==['acquire','--swimmer-masks']:
        call('v3_swimmer_masks')
        return call('v3_mask_audit')
    if sys.argv[1:]==['audit','--swimmer-masks']:
        return call('v3_mask_audit')
    if sys.argv[1:]==['audit','--pool']:
        return call('v3_surf_audit','--pool','--audit-only')
    if sys.argv[1:]==['pretrain','--screen-pool']:
        return call('v3_surf_audit','--pool')
    if sys.argv[1:]==['acquire','--surf-medium']:
        return call('v3_surf_medium')
    if sys.argv[1:]==['audit','--surf-person']:
        call('v3_surf_person')
        return call('v3_surf_inventory')
    if sys.argv[1:]==['track-eval','--surf-concurrent']:
        return call('v3_surf_concurrent')
    if sys.argv[1:] in (['track-eval','--concurrent-video'],['track-eval','--concurrent-video','--pool']):
        batch=sys.argv[3:]
        call('v3_concurrent_extract',*batch)
        call('v3_concurrent_parity',*batch)
        return call('v3_concurrent_water',*batch)
    if sys.argv[1:]==['acquire','--surf-compare']:
        return call('v3_surf_compare')
    if sys.argv[1:]==['track-eval','--support-clock']:
        return call('v3_support_clock')
    if sys.argv[1:]==['acquire','--surf']:
        call('v3_rescue_next','--surf')
        return call('v3_surf_audit')
    if sys.argv[1:]==['pretrain','--extra-water']:
        return call('v3_ssl_extra')
    if sys.argv[1:]==['pretrain','--screened-water']:
        return call('v3_ssl_screened')
    if sys.argv[1:]==['pretrain','--disjoint']:
        call('v3_ssl_disjoint')
        return call('v3_disjoint_verify')
    if sys.argv[1:]==['train-motion','--disjoint-transfer']:
        return call('v3_disjoint_transfer')
    if sys.argv[1:]==['track-eval','--mob']:
        for step in ('detect','pairs','weak','resolution','shift','attribution','anchor','audit'):
            call('v3_mob_'+step)
        return
    if sys.argv[1:]==['track-eval','--anchor']:
        call('v3_anchor_regression')
        call('v3_anchor_parity')
        return call('v3_red_audit','--experiment','F3_anchor')
    if sys.argv[1:]==['track-eval','--bridge']:
        return call('v3_mob_bridge')
    if sys.argv[1:]==['track-eval','--continuous']:
        call('v3_mob_continuous')
        return call('v3_continuous_audit')
    if sys.argv[1:]==['auto-review','--roles']:
        call('v3_role_sources')
        call('v3_role_triage')
        return call('v3_role_gate')
    if sys.argv[1:]==['auto-review','--disposition']:
        call('v3_clean_disposition')
        return call('v3_dense_lineage')
    if sys.argv[1:]==['auto-review','--dense']:
        call('v3_dense_review')
        return call('v3_dense_windows')
    if sys.argv[1:]==['auto-review','--fixtures']:
        return call('v3_fixture_review')
    if sys.argv[1:]==['track-eval','--swim2']:
        call('v3_swim2_retrack')
        return call('v3_support_audit')
    if sys.argv[1:]==['train-motion','--diagnostic-gaps']:
        call('v3_dropout_transfer')
        return call('v3_gap_verify')
    if sys.argv[1:]==['auto-review','--wide']:
        return call('v3_person_context')
    if len(sys.argv)>1 and sys.argv[1] in ROUTES:
        mode=sys.argv[1]
        args=sys.argv[2:] if mode in ('track-eval','split','auto-review') else sys.argv[1:]
        return call(ROUTES[mode],*args)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=MODES)
    for name in ('manifest','out','folds','split','seal','receipt','labels','baseline','inference-receipt'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--receipt-sha256')
    p.add_argument('--rehearsal',action='store_true',help='score fixed E14/E26 regression data only')
    p.add_argument('--branch',choices=['surface','aerial'],default='surface')
    p.add_argument('--device',default='cpu')
    p.add_argument('--highres',action='store_true',help='diagnostic tiled inference at 960 pixels')
    variants=p.add_mutually_exclusive_group()
    variants.add_argument('--expanded',action='store_true',help='pretrain E23c on additional DVIDS windows')
    variants.add_argument('--water-only',action='store_true',help='pretrain E23d on screened additions')
    p.add_argument('--seed',type=int,choices=(42,123,2026),default=42)
    p.add_argument('--ssl-fold',type=int,choices=range(5),help='initialize surface training from the chosen E23d fold')
    p.add_argument('--cache',type=Path,default=O/'tracking/E19')
    args=p.parse_args()
    if (args.expanded or args.water_only) and args.mode!='pretrain':p.error('training variants require pretrain')
    if args.mode not in ('pretrain','train-motion') and args.seed!=42:p.error('--seed requires pretrain or train-motion')
    result=run(args)
    if result:print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    try:main()
    except (ValueError,KeyError,OSError,subprocess.CalledProcessError) as e:
        sys.exit('Blocked: '+str(e))
