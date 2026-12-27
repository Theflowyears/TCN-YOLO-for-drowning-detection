"""Audit-only identity and interval trace. No inferred identity or candidate label earns credit."""
import collections
import itertools
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from v3_registry import DB,R,OUT,dumps,read,write
from v3_review_media import records,sha
from v3_review_import import decision


def overlap(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda r:(r[2]-r[0])*(r[3]-r[1])
    return x*y/max(1e-12,area(a)+area(b)-x*y)


def cross_checks(observations,roles):
    pairs=collections.defaultdict(list)
    for (h,f),people in observations.items():
        for (a,x),(b,y) in itertools.combinations(sorted(people),2):
            pairs[h,a,b].append((f,overlap(x,y)))
    for (h,a,b),frames in sorted(pairs.items()):
        common=[f for f,iou in frames if iou>=.3]
        yield dict(source_sha256=h,tracks=[a,b],common_samples=len(frames),overlap_frames=common,
                   peak_iou=max(iou for f,iou in frames),different_proposed_labels=roles[a]!=roles[b])


def trace(db):
    original=records()
    media=read(OUT/'media.json')
    offset=read(OUT/'offsets.json')
    sources={}
    for r in db.execute('SELECT * FROM Sources'):
        p=Path(r['path'])
        if sha(p)!=r['sha']:
            raise ValueError('source changed')
        info=next((q for q in [p.with_suffix('.source.json'),p.with_suffix(p.suffix+'.json')] if q.is_file()),None)
        meta=read(info) if info else {}
        sources[r['sha']]=dict(source=r['source'] or meta.get('source'),source_file=p.name,
              session=r['group_id'],license_hint=r['license_hint'] or meta.get('rights') or meta.get('license'),
              sidecar=str(info) if info else None,sidecar_sha256=sha(info) if info else None,
              sidecar_mismatch=bool(meta.get('sha256') and meta['sha256']!=r['sha']))
    frames=collections.defaultdict(list)
    windows=collections.defaultdict(list)
    for row in db.execute('SELECT * FROM Windows ORDER BY id'):
        windows[row['track']].append(row['id'])
    tracks={}
    checked={}
    for row in db.execute('SELECT * FROM Tracks ORDER BY batch,id'):
        t=row['id']
        h=row['source_sha256']
        r=original[t]
        clip=media[t]
        if clip['file'] not in checked:
            checked[clip['file']]=sha(OUT/clip['file'])
        if checked[clip['file']]!=clip['clip_sha256'] or clip['source_sha256']!=h or r['sha256']!=h:
            raise ValueError('clip mismatch')
        times=[]
        for f,b in db.execute('SELECT frame,box FROM Frames WHERE track=? ORDER BY frame',(t,)):
            times.append(f)
            frames[h,f].append((t,json.loads(b)))
        signed=[dict(s) for s in db.execute('SELECT * FROM CurrentEvents WHERE id=?',(t,))]
        votes=[dict(v) for v in db.execute('SELECT revision,digest FROM Reviews WHERE track=?',(t,))]
        probe=dict(outcome='annotated',coexist=False,segments=[dict(role='swimmer',state='normal')])
        second=decision(db,row,[probe])=='pending_review'
        tracks[t]=dict(**sources[h],source_sha256=h,track=t,batch=row['batch'],view=row['view'],
            candidate_frames=[row['first'],row['stop']],observed_original_frames=times,
            windows=windows[t],proposed_role=row['proposed_role'],historical_note=r.get('note'),
            original_video_id=r.get('video'),anchors=len(r['anchors']),clip=clip['file'],
            clip_sha256=clip['clip_sha256'],proxy_offset=offset.get(clip['file'],0),
            status=row['status'],review_evidence=votes,current_signed_segments=signed,
            minimum_reviews_before_role_check=1+int(second),concurrent_candidates=[],overlap_candidates=[])
    pairs=list(cross_checks(frames,{t:r['label'] for t,r in original.items()}))
    for pair in pairs:
        a,b=pair['tracks']
        for x,y in [(a,b),(b,a)]:
            tracks[x]['concurrent_candidates'].append(y)
            if pair['overlap_frames']:
                tracks[x]['overlap_candidates'].append(y)
    report=dict(sources=len(sources),proxies=len(checked),tracks=len(tracks),unique_frames=len(frames),
                observations=sum(map(len,frames.values())),windows=sum(map(len,windows.values())),
                rights_hints=sum(bool(s['license_hint']) for s in sources.values()),
                sidecar_mismatches=sum(s['sidecar_mismatch'] for s in sources.values()),
                historical_note_tracks=sum(bool(t['historical_note']) for t in tracks.values()),
                concurrent_pairs=len(pairs),overlap_pairs=sum(bool(p['overlap_frames']) for p in pairs),
                overlap_different_proposed_labels=sum(bool(p['overlap_frames']) and p['different_proposed_labels'] for p in pairs),
                minimum_initial_review_records=sum(t['minimum_reviews_before_role_check'] for t in tracks.values()),
                signed_segments=sum(len(t['current_signed_segments']) for t in tracks.values()),
                unresolved_identity_tracks=sum(not t['current_signed_segments'] for t in tracks.values()),
                note='Frame ranges are half-open. Concurrent candidate IDs and box overlaps are review cues only. Check permission, source identity and event evidence separately.')
    write(R/'identity_trace.jsonl',''.join(dumps(t)+'\n' for t in tracks.values()))
    write(R/'identity_overlap.jsonl',''.join(dumps(p)+'\n' for p in pairs))
    write(R/'identity_summary.json',json.dumps(report,indent=2))
    priority=['# 审核管理员清单','',
              '仅供安排复核，不要在初审时展示。历史正负标签不同的同帧候选中，以下人员框曾达到 IoU 0.30。请先分别核实身份，再核实角色和事件起止。禁止直接合并轨迹或沿用历史标签。','',
              '| 原片 | 候选编号 | 共同观测数 | 重叠观测数 | 首次重叠原帧 | 最大 IoU |',
              '|---|---|---:|---:|---:|---:|']
    for p in sorted(pairs,key=lambda x:-x['peak_iou']):
        if p['overlap_frames'] and p['different_proposed_labels']:
            a,b=p['tracks']
            priority.append(f"| {tracks[a]['original_video_id']} | {a} / {b} | {p['common_samples']} | "
                            f"{len(p['overlap_frames'])} | {min(p['overlap_frames'])} | {p['peak_iou']:.3f} |")
    priority.extend(['','详情见 identity_trace.jsonl 和 identity_overlap.jsonl。审核后重新运行 scripts/v3_review_trace.py 更新当前生效记录。'])
    write(R/'priority_review.md','\n'.join(priority)+'\n')
    print(report)


if __name__=='__main__':
    db=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    try:
        trace(db)
    finally:
        db.close()
