"""Inventory all historical evaluation manifests and conservatively block recording aliases."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from drone_rescue.data.manifest import source_group_identity


def sha(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def identity(value):
    return source_group_identity(value.strip().casefold())


def manifests(folder):
    for path in sorted(folder.glob('*.json')):
        with path.open('r',encoding='utf-8-sig') as f:
            if not f.read(256).lstrip().startswith('['):
                continue
            f.seek(0)
            data=json.load(f)
        if not isinstance(data,list):
            continue
        for entry in data:
            if isinstance(entry,dict) and entry.get('split') in ('test','val','regression') and entry.get('video'):
                yield path,entry


def protection(folder,records=()):
    blocked=set()
    files={}
    manifests_used=set()
    missing=set()
    for manifest,row in manifests(folder):
        path=(manifest.parent/row['video']).resolve()
        manifests_used.add(manifest.name)
        blocked.update([('group',identity(row['group'])),('video',path.stem.casefold())])
        if row.get('video_sha256'):
            blocked.add(('hash',row['video_sha256'].lower()))
        if not path.is_file():
            missing.add(str(path))
            continue
        if path not in files:
            files[path]=sha(path)
        blocked.add(('hash',files[path]))
    if not manifests_used:
        raise ValueError('historical evaluation registry empty')
    records=list(records)
    keys=[{('group',identity(row['group'])),('video',Path(row['path']).stem.casefold()),
           ('hash',row['sha256'].lower())} for row in records]
    # Keep the alias graph even when a later request contains only a renamed file.
    aliases = []
    for filename in ('online_motion.json', 'both_motion.json'):
        catalog = folder / 'maritime_pretraining' / filename
        if catalog.is_file():
            for row in json.loads(catalog.read_text(encoding='utf-8-sig'))['sources']:
                aliases.append({('group', identity(row['group'])),
                                ('video', str(row['video']).casefold()),
                                ('hash', row['sha256'].lower())})
    # Different exports often use a video ID in one manifest and a named session in another.
    changed=True
    while changed:
        before=len(blocked)
        for ids in keys + aliases:
            if ids & blocked:
                blocked.update(ids)
        changed=len(blocked)!=before
    excluded=[i for i,ids in enumerate(keys) if ids & blocked]
    return dict(manifests=sorted(manifests_used),missing=sorted(missing),
                blocked={k:sorted(v for name,v in blocked if name==k) for k in ('group','video','hash')},
                excluded=excluded)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tracks',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    tracks=json.loads(args.tracks.read_text())
    result=protection(ROOT/'outputs/joint',tracks)
    reserved=result['blocked']
    known={r['sha256'] for r in tracks}
    candidates=[]
    for video in sorted((ROOT/'data/external/dvids_water_rescue').glob('*.mp4')):
        path=video.with_suffix('.source.json')
        if not path.exists():
            candidates.append(dict(path=str(video),status='missing_metadata'))
            continue
        meta=json.loads(path.read_text())
        digest=sha(video)
        if digest!=meta['sha256']:
            status='changed_source'
        elif digest in reserved['hash'] or video.stem.casefold() in reserved['video']:
            status='protected'
        elif digest in known:
            status='previously_indexed'
        else:
            status='requires_session_and_role_review'
        known.add(digest)
        candidates.append(dict(path=str(video),status=status,sha256=digest,rights=meta['rights'],
                               source=meta['source'],frames=meta.get('frames'),fps=meta.get('fps')))
    result['inventory']=candidates
    result['count_by_status']={k:sum(i['status']==k for i in candidates) for k in sorted({i['status'] for i in candidates})}
    args.out.write_text(json.dumps(result,indent=2))
    print(len(result['manifests']),len(result['missing']),result['excluded'],result['count_by_status'])


if __name__=='__main__':
    main()
