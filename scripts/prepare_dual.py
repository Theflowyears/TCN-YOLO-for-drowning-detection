"""Freeze historical inputs and construct diagnostic-only v2 training views."""
import hashlib
import json
from pathlib import Path
import re
import sys
from collections import Counter
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.train_video_clip_head import load_blocked_groups, identity

V = Path('outputs/experiments/joint_1216')
O = V.parent/'dual_v2'


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def canonical(name):
    name = identity(name)
    aliases = {'dvids:okinawa_watercraft_2024':'dvids:921312',
               'dvids:mcbh_north_beach_20240523':'dvids:925806',
               'dvids:bodega_bay_surface_swimmers_2020':'dvids:739126'}
    if 'malta' in name:
        # The historic feature cache lacks session hashes for several Malta crops.
        return 'malta:held_together'
    return aliases.get(name,name)


def components(rows):
    parents = {}
    def find(k):
        while parents.setdefault(k,k) != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k
    keys = []
    for row in rows:
        a = ('group', canonical(row['group']))
        keys.append(a)
        for key in ('source_sha256','parent_sha256','session_id','actor_session','duplicate_cluster','video_id'):
            if row.get(key):
                b = ('source' if key.endswith('sha256') else key,str(row[key]).casefold())
                i,j=find(a),find(b)
                parents[max(i,j)] = min(i,j)
    owners = {}
    for key,row in zip(keys,rows,strict=True):
        group = find(key)[1]
        if owners.setdefault(group,row['split']) != row['split']:
            raise ValueError('partition conflict '+group)
        row['canonical_group']=group
    return rows


def main():
    O.mkdir(exist_ok=True)
    files = [Path('configs/cooperative_replay.json'),Path('outputs/joint/maritime-waterborne-rescue-diagnostic.json')]
    for d in V.parent.glob('*'):
        if d.name in ('joint_1214','joint_1215','joint_1216','rescue_v2_1212'):
            files.extend(p for p in d.rglob('*') if p.suffix in {'.json','.jsonl','.pt','.pth','.yaml','.csv','.txt'}
                         and 'labels' not in p.parts and p.is_file())
    for cfg in [files[0], V/'cooperative_v1216.json',V/'calibrated_video/policy.json']:
        for item in read(cfg).values():
            if isinstance(item,dict) and 'sha256' in item:
                assert sha(item['path'])==item['sha256']
                files.append(Path(item['path']))
    for name in ['swin3d_t-7615ae03.pth','r2plus1d_18-91a641e6.pth']:
        files.append(Path(torch.hub.get_dir())/'checkpoints'/name)
    frozen={str(p):sha(p) for p in sorted(set(files))}
    target=O/'snapshot.json'
    if target.exists() and read(target)!=frozen:
        raise ValueError('historical inputs changed')
    target.write_text(json.dumps(frozen,indent=2))
    images={}
    for name in ['v8_dual_train','surface_val','aerial_val']:
        images[name]={sha(p):p for p in (V/'detection_v8'/(name+'.txt')).read_text().splitlines()}
    assert not set(images['v8_dual_train']).intersection(set(images['surface_val'])|set(images['aerial_val']))
    (O/'unique_train.txt').write_text(''.join(p+'\n' for p in images['v8_dual_train'].values()))
    blocked = {canonical(i) for i in load_blocked_groups()}
    data=torch.load(V/'drills_v6_clean_32d/features.pt',map_location='cpu',weights_only=True)
    rows=[dict(group=g,source_sha256=h,split='train',view=w,frame_ids=list(map(int,f)),track_id=str(t),label=int(y))
          for g,h,w,f,t,y in zip(*(data[k] for k in ('groups','source_sha256','views','frame_ids','track_ids','labels')),strict=True)]
    components(rows)
    if {canonical(r['group']) for r in rows}&blocked:
        raise ValueError('blocked motion group')
    data['groups']=[r['canonical_group'] for r in rows]
    torch.save(data,O/'motion.pt')
    cache=V/'video_clip_clean/aligned_video_clean.pt'
    assert sha(cache)==read(V/'oof_layer2_combined.json')['cache_sha256']
    b=torch.load(cache,map_location='cpu',weights_only=False)
    b['g']=list(map(canonical,b['g']))
    if set(b['g'])&blocked:
        raise ValueError('blocked video group')
    torch.save(b,O/'semantic.pt')
    with (O/'tracks.jsonl').open('w') as f:
        for row in rows:
            print(json.dumps(dict(row,reviewed=False)),file=f)
    result=dict(diagnostic_only=True,images=len(images['v8_dual_train']),motion=Counter(data['groups']),
                semantic=Counter(b['g']),unique_frames=len({(r['source_sha256'],i) for r in rows for i in r['frame_ids']}))
    (O/'inventory.json').write_text(json.dumps(result,indent=2))
    print(len(frozen),result['images'],result['unique_frames'])


if __name__=='__main__':
    main()
