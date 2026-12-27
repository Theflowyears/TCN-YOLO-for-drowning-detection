"""Freeze signed training frames. A freeze is not a quota or deployment approval.

--manifest is an array of sources with source_sha256, group, session_id, split
(train/development/regression/blind), license, license_ok=true, rights_evidence
(local file relative to manifest), rights_sha256. Optional ssl_frames holds
the complete allocation of original frame indices for that source; no
self-supervised allocation is inferred from missing or unknown labels.
Each training source must exist in the fixed V3 registry. To join detector
outputs use the canonical group, track ID and frame in the frozen records.
"""
import argparse
import hashlib
from urllib.parse import unquote
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from prepare_dual import components,canonical,read,sha,ROOT
from v3_registry import DB,digest
from v3_review_import import OUT,decision,validate,required_text
from scripts.historical_holdouts import protection


def protected():
    old=protection(ROOT/'outputs/joint')
    if old['missing']:
        raise ValueError('incomplete history protection')
    rows=read(ROOT/'outputs/experiments/joint_1215/dvids_triage/inventory.json')['rows']
    blind=[r for r in rows if r['bucket']=='blind_test_candidate']
    return (set(map(canonical,old['blocked']['group']))|{canonical(r['group']) for r in blind}|{'dvids:743305'},
            set(old['blocked']['hash'])|{r['sha256'] for r in blind},
            set(old['blocked']['video'])|{str(r['video_id']) for r in blind}|{'743305'})


def ssl_exposure(root):
    """Include validation sources used to select SSL checkpoints, even rejected runs."""
    import torch
    exposed=set()
    groups=set()
    for path in sorted((root/'pretraining').glob('E23*/*/fold*.pt')):
        data=torch.load(path,map_location='cpu',weights_only=True)
        if len(data['features'])!=len(data['sources']):
            raise ValueError('incomplete SSL exposure record')
        for h,g in zip(data['sources'],data['clips'],strict=True):
            exposed.add(h)
            groups.add(canonical(g))
    overlap=root/'acquisition/dvids_overlap/report.json'
    if overlap.exists():
        records=read(overlap)
        # Withhold the entire connected set pending disambiguation of shared footage.
        changed=True
        while changed:
            changed=False
            for hit in records['matches']:
                pair=[records['rows'][hit[k]] for k in ('uid','other')]
                if any(v['sha256'] in exposed or canonical(v['group']) in groups for v in pair):
                    for v in pair:
                        g=canonical(v['group'])
                        if v['sha256'] not in exposed or g not in groups:
                            exposed.add(v['sha256'])
                            groups.add(g)
                            changed=True
    return exposed,groups


def mot_exposure(root):
    """All selected sequences were inspected. Keep diagnostic exposure out of evaluation."""
    folder=root/'acquisition/sea_mot'
    manifest=folder/'pilot.json'
    if not manifest.exists():
        if (root/'tracking/sea_mot/progress.json').exists():
            raise ValueError('missing MOT exposure ledger')
        return set(),set(),set()
    report=root/'tracking/sea_mot/report.json'
    if report.exists() and read(report)['manifest']!=sha(manifest):
        raise ValueError('changed MOT exposure ledger')
    data=read(manifest)
    ids=[r['id'] for c in data['clips'] for r in c['frames']]
    files=data['files']
    if (len(ids)!=len(set(ids)) or len(files)!=len(ids)
        or set(ids)!={r['id'] for r in files} or not ids):
        raise ValueError('incomplete MOT exposure ledger')
    return ({r['sha256'] for r in files},{c['day'] for c in data['clips']},
            {r['source'].casefold() for c in data['clips'] for r in c['frames']})


def mot_conflict(row,exposure):
    hashes,days,names=exposure
    if row.get('source_sha256') in hashes or row.get('parent_sha256') in hashes:
        return True
    provenance=' '.join(str(row.get(k,'')) for k in ('dataset','group','session_id','source_url'))
    if 'seadronessee' not in re.sub('[^a-z0-9]','',provenance.casefold()):
        return False
    video=str(row.get('video_id','')).replace('\\','/').split('/')[-1].casefold()
    return (video in names or any(day in provenance or day==str(row.get('capture_date',''))[:10]
                                  for day in days))


def swim2_exposure(root):
    directory=root/'acquisition/malta/domain'
    path=directory/'report.json'
    if not path.exists():
        if (directory/'lineage.json').exists():raise ValueError('missing SWIM2 audit')
        return set()
    data=read(path)
    hashes={r['source'] for r in data['rows']}
    if (not hashes or len(hashes)!=data['unique'] or len(hashes)!=len(data['rows'])
            or data['code']!=sha(ROOT/'scripts/v3_swim2_domain.py')
            or any(not re.fullmatch('[a-f0-9]{64}',h) for h in hashes)
            or any(sha(directory/(r['source']+'.json'))!=r['evidence'] for r in data['rows'])):
        raise ValueError('invalid SWIM2 exposure ledger')
    return hashes


def swim2_conflict(row,hashes):
    if row.get('source_sha256') in hashes or row.get('parent_sha256') in hashes:
        return True
    text=' '.join(str(row.get(k,'')) for k in ('dataset','group','session_id','video_id','source_url','path'))
    return bool(hashes) and ('swim2' in re.sub('[^a-z0-9]','',text.casefold())
                             or bool(re.search(r'zenodo.org/records/(19882319|19912136)\b',text.casefold())))


def pool_exposure():
    ids=read(Path(__file__).with_name('v3_pool_exposure.json'))['exposed_ids']
    digest=hashlib.sha256('\n'.join(ids).encode()).hexdigest()
    if digest!='faebaae67ac18eda40fdfb274bcbf4463bfe89a3f3a29494117fdf7fa474f46a':
        raise ValueError('changed pool exposure ledger')
    return {s.casefold() for s in ids}


def pool_conflict(row,ids):
    # Earlier source normalization may already have lowercased video_id.
    fields=('dataset','group','session_id','video_id','parent_video_id','source','source_url',
            'url','parent_url','path','source_file','original_url','video')
    text=unquote(' '.join(str(row.get(k,'')) for k in fields)).casefold()
    return any(i in text for i in ids)


def check_sources(db,path):
    excluded,hashes,videos=protected()
    seen_v2=[json.loads(line) for line in (ROOT/'outputs/experiments/dual_v2/tracks.jsonl').read_text().splitlines()]
    old_groups={canonical(row['group']) for row in seen_v2}
    old_hashes={row['source_sha256'] for row in seen_v2}
    rows=read(path)
    if not isinstance(rows,list) or not rows:
        raise ValueError('nonempty source array required')
    if any(r['split'] in ('development','blind') for r in rows):
        pool=pool_exposure()
        swim2=swim2_exposure(ROOT/'outputs/experiments/dual_v3')
        mot=mot_exposure(ROOT/'outputs/experiments/dual_v3')
        used,groups=ssl_exposure(ROOT/'outputs/experiments/dual_v3')
        old_hashes.update(used)
        old_groups.update(groups)
    sources={}
    allocated=set()
    for r in rows:
        h=r['source_sha256']
        if not re.fullmatch('[0-9a-f]{64}',h) or h in sources:
            raise ValueError('invalid or repeated source hash')
        sources[h]=r
        if r['split'] in ('development','blind') and swim2_conflict(r,swim2):
            raise ValueError('SWIM2 historical exposure')
        if r['split'] in ('development','blind') and mot_conflict(r,mot):
            raise ValueError('SeaDronesSee MOT diagnostic exposure')
        for key in ('group','session_id','license','rights_evidence'):
            required_text(r.get(key))
        if r.get('license_ok') is not True:
            raise ValueError('unconfirmed license')
        proof=(path.parent/r['rights_evidence']).resolve(strict=True)
        if not proof.stat().st_size or sha(proof)!=r['rights_sha256']:
            raise ValueError('changed license evidence')
        if r['split'] not in ('train','development','regression','blind'):
            raise ValueError('invalid partition')
        if r['split'] in ('development','blind') and (
                h in old_hashes or r.get('parent_sha256') in old_hashes or canonical(r['group']) in old_groups):
            raise ValueError('historical training exposure')
        for key in ('session_id','actor_session','video_id','duplicate_cluster'):
            if key in r:
                r[key]=required_text(str(r[key]) if isinstance(r[key],int) else r[key]).casefold()
        if (r['split'] in ('development','blind') and r.get('video_id','').isdigit()
                and canonical('dvids:'+r['video_id']) in old_groups):
            raise ValueError('historical training video ID')
        if 'parent_sha256' in r and not re.fullmatch('[0-9a-f]{64}',r['parent_sha256']):
            raise ValueError('invalid parent')
        if r['split']!='regression' and (
                h in hashes or r.get('parent_sha256') in hashes or canonical(r['group']) in excluded or
                r.get('video_id') in videos):
            raise ValueError('historical or reserved source')
        source=db.execute('SELECT * FROM Sources WHERE sha=?',(h,)).fetchone()
        if r['split'] in ('development','blind') and (
                pool_conflict(r,pool) or (source and pool_conflict(dict(source),pool))):
            raise ValueError('pool annotation exposure')
        if source:
            if canonical(source['group_id'])!=canonical(r['group']) or r['split']=='blind':
                raise ValueError('source identity or blind exposure mismatch')
            if r['split']!='regression' and Path(source['path']).stem.casefold() in videos:
                raise ValueError('protected recording')
        if r['split']=='train':
            if r.get('parent_sha256') or not source or sha(source['path'])!=h:
                raise ValueError('unknown or changed training recording')
        ssl=r.get('ssl_frames',[])
        if not isinstance(ssl,list):
            raise ValueError('expected frame list')
        for f in ssl:
            if (r['split']!='train' or type(f)!=int or not 0<=f<source['nframes'] or
                    (h,f) in allocated):
                raise ValueError('bad or repeated SSL frame')
            allocated.add((h,f))
    components(rows)
    return sources,allocated


def review_segments(db,track,media):
    events=[dict(r) for r in db.execute('SELECT * FROM CurrentEvents WHERE id=? ORDER BY start',(track['id'],))]
    if not events:
        raise ValueError('no signed segments')
    rev=events[0]['revision']
    clip=media[track['id']]
    if (clip['source_sha256']!=track['source_sha256'] or
            sha(OUT/clip['file'])!=clip['clip_sha256']):
        raise ValueError('review clip changed')
    votes=[]
    for row in db.execute('SELECT * FROM Reviews WHERE track=? AND revision=? ORDER BY id',(track['id'],rev)):
        v=json.loads(row['payload'])
        if (digest(v)!=row['digest'] or v['revision']!=rev or v['track']!=track['id']
                or v['source_sha256']!=track['source_sha256'] or v['clip_sha256']!=clip['clip_sha256']
                or required_text(v['reviewer']).casefold()!=row['reviewer'] or v['outcome']!='annotated'):
            raise ValueError('review provenance mismatch')
        required_text(v.get('rights_evidence'))
        required_text(v.get('evidence'))
        votes.append(v)
    if not votes or decision(db,track,votes)!=track['status']:
        raise ValueError('missing or conflicting review')
    start=clip['start']
    for s,e in zip(votes[0]['segments'],events,strict=True):
        start=validate(s,start,clip['end'])
        if any(s[k]!=e[k] for k in ('start','stop','person','state','behavior','occluded','role')):
            raise ValueError('reviewed event changed')
    return events


def confirmed_gap(events,i):
    """A missing label is usable only inside a contiguous known-person span."""
    person=events[i]['person'].strip().casefold()
    if person in ('','unknown','?','none','n/a','unverified','未知','不确定'):
        return False
    for step in (-1,1):
        j=i
        while events[j]['state']=='unknown' or events[j]['occluded']:
            j+=step
            if not 0<=j<len(events) or events[j]['person']!=events[i]['person']:
                return False
            a,b=sorted((j,j-step))
            if events[a]['stop']!=events[b]['start']:
                return False
    return True


def signed_frames(db,sources,ssl):
    out=[]
    people=set()
    media=read(OUT/'media.json')
    original={}
    signature=db.execute("SELECT value FROM Snapshot WHERE key='inputs'").fetchone()
    if signature:
        base=ROOT/'outputs/experiments'
        old=base/'joint_1216/drills_v6_32d'
        files=[old/'sources.json',base/'joint_1216/drills_v6_clean_32d/auto_tracks_v6_clean.json',
               base/'dual_v2/tracks.jsonl',old/'frames.jsonl']
        if digest({p.name:sha(p) for p in files})!=signature[0]:
            raise ValueError('candidate registry inputs changed')
        original={(str(r['track']),r['frame']):r for r in map(json.loads,files[-1].read_text().splitlines())}
    for t in db.execute('SELECT * FROM Tracks WHERE id IN (SELECT id FROM CurrentEvents) ORDER BY id'):
        h=t['source_sha256']
        r=sources.get(h)
        if not r or r['split']!='train':
            continue
        if t['view'] not in ('surface','aerial'):
            raise ValueError('unknown camera domain')
        events=review_segments(db,t,media)
        source=db.execute('SELECT * FROM Sources WHERE sha=?',(h,)).fetchone()
        for i,e in enumerate(events):
            masked=bool(e['occluded']) or e['state']=='unknown'
            if masked and not confirmed_gap(events,i):
                continue
            for f in db.execute('SELECT * FROM Frames WHERE track=? AND frame>=? AND frame<? ORDER BY frame',
                                (t['id'],e['start'],e['stop'])):
                frame=f['frame']
                if (h,frame) in ssl:
                    raise ValueError('supervised / self-supervised frame overlap')
                key=(h,e['person'],frame)
                if key in people:
                    raise ValueError('multiple tracks claim the same person')
                people.add(key)
                box=json.loads(f['box'])
                if not 0<=frame<source['nframes'] or abs(frame/source['fps']-f['seconds'])>.001:
                    raise ValueError('misaligned original frame')
                if signature and t['origin'] in ('auto','historical'):
                    oldrow=original[t['id'],frame]
                    if oldrow['source_sha256']!=h or oldrow['box']!=box or oldrow['view']!=t['view']:
                        raise ValueError('original proposal geometry changed')
                l,top,right,bottom=box
                if not (0<=l<right<=1 and 0<=top<bottom<=1):
                    raise ValueError('invalid training box')
                out.append(dict(source_sha256=h,track_id=t['id'],frame=frame,person=e['person'],
                                label=-100 if masked else int(e['state']=='distress'),masked=masked,
                                box=box,group=r['canonical_group'],
                                view=t['view'],revision=e['revision'],role=e['role'],behavior=e['behavior']))
    if not any(not a['masked'] for a in out):
        raise ValueError('zero signed, visible training frames after source and event filtering')
    return out


def snapshot(manifest):
    if not DB.is_file():
        raise ValueError('registry missing, run audit')
    with closing(sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        db.execute('BEGIN')
        if not db.execute('SELECT 1 FROM CurrentEvents LIMIT 1').fetchone():
            raise ValueError('zero signed events in CurrentEvents; finish independent review before freezing')
        path=Path(manifest).resolve(strict=True)
        before=sha(path)
        database=sha(DB)
        sources,ssl=check_sources(db,path)
        frames=signed_frames(db,sources,ssl)
        if before!=sha(path) or database!=sha(DB):
            raise ValueError('source manifest or registry changed during freeze')
        return dict(schema_version=3,manifest=str(path),manifest_sha256=before,registry_sha256=database,
                    logical_sha256=digest(list(db.iterdump())),sources=list(sources.values()),
                    supervised_unique=len({(f['source_sha256'],f['frame']) for f in frames if not f['masked']}),
                    masked_slots=sum(f['masked'] for f in frames),
                    ssl_allocated=len(ssl),approved=frames)


def freeze(manifest,out):
    data=snapshot(manifest)
    target=Path(out)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x',encoding='utf-8') as stream:
        json.dump(dict(data,partition_sha256=digest(data)),stream,ensure_ascii=False,allow_nan=False)
    return data


def load_approved(path):
    frozen=read(path)
    if frozen.pop('partition_sha256')!=digest(frozen):
        raise ValueError('frozen partition digest mismatch')
    if frozen['registry_sha256']!=sha(DB) or frozen!=snapshot(frozen['manifest']):
        raise ValueError('frozen inputs changed, create a new partition')
    return {(a['source_sha256'],str(a['track_id']),a['frame']):a for a in frozen['approved']}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args(argv)
    try:
        data=freeze(args.manifest,args.out)
    except (ValueError,KeyError,OSError,sqlite3.Error) as exc:
        parser.error(str(exc))
    print(data['supervised_unique'],'unique signed frames')


if __name__=='__main__':
    main()
