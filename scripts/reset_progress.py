"""Inspect phase-one outputs. Does not authorize training or promote labels."""
from reset_batches import batch_files
from pathlib import Path
from datetime import datetime, timezone
import json,hashlib,shutil
from reset_fragments import ROOT

def inspect_queue(base):
    pending=[]; done=[]; broken=[]; videos=[]
    index=base/'registry/reset_overlap/assets.jsonl'
    checked={x['path']:x['sha256'] for x in map(json.loads,index.read_text().splitlines())} if index.exists() else {}
    incomplete=[]
    blocked=[]
    for folder in sorted(batch_files((base/'acquisition'))):
        if not folder.is_dir():continue
        manifest=folder/'manifest.json'
        if not (manifest.exists() or (folder/'queue.json').exists() or any(folder.glob('*.mp4')) or any(folder.glob('*.part'))):
            continue
        if not (folder/'report.json').exists():incomplete.append(folder.name)
        if manifest.exists():
            try:
                for row in json.loads(manifest.read_text(encoding='utf8')):
                    if row['status']=='blocked':blocked.append([row['url'],row.get('error')])
            except (ValueError,KeyError,TypeError):broken.append([folder.name,'invalid manifest'])
    for p in sorted(batch_files((base/'acquisition'),'*.mp4')):
        try:
            meta=json.loads(p.with_suffix('.json').read_text(encoding='utf8'))
            with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
            if meta['sha256']!=h or meta.get('rights') is not True or meta.get('blind')!=0 or meta.get('status')!='pending_review' or meta['path']!=p.relative_to(base.parents[2]).as_posix():
                raise ValueError('source metadata or isolation')
            manifest=json.loads((p.parent/'manifest.json').read_text(encoding='utf8'))
            if not any(row.get('sha256')==h and row.get('status')=='pending_review' for row in manifest):
                raise ValueError('file not accepted by acquisition manifest')
            videos.append(meta)
            if checked.get(meta['path'])!=h:pending.append('overlap:'+p.stem)
            audit=base/'annotation/reset_people'/(p.stem+'.json')
            if not audit.exists():
                pending.append('people:'+p.stem)
                continue
            record=json.loads(audit.read_text())
            stats=record['stats']
            expected=int(meta['seconds']*10)
            times={str(round(i*meta['fps']/10)) for i in range(expected)}
            if not record.get('key') or stats['source_sha256']!=h or stats['samples']!=expected or any(set(record[k])!=times for k in ['teacher','detector','pairs']):
                raise ValueError('stale or incomplete detection')
            done.append(dict(id=p.stem,samples=expected,paired=stats['unambiguous_pair_frames']))
        except (OSError,ValueError,KeyError,TypeError) as e:broken.append([p.name,str(e)])
    return dict(checked_at=datetime.now(timezone.utc).isoformat(),free_gib=round(shutil.disk_usage(base).free/2**30,2),
                video_count=len(videos),unique_files=len(set(x['sha256'] for x in videos)),raw_frames=sum(x['frames'] for x in videos),
                people=done,pending=pending,broken=broken,partial_files=[p.name for p in batch_files((base/'acquisition'),'*.part')],
                unfinished_batches=incomplete,blocked_sources=blocked,stage='data_only',next='verify_roles_and_find_labeled_sources' if videos and not (pending or broken or incomplete) else 'check_intake',
                training_authorized=False)

if __name__=='__main__':
    r=inspect_queue(ROOT)
    out=ROOT/'registry/reset_progress'
    out.mkdir(exist_ok=True)
    payload=json.dumps(r,ensure_ascii=False)
    with (out/'history.jsonl').open('a',encoding='utf8') as f:f.write(payload+'\n')
    print(payload)
