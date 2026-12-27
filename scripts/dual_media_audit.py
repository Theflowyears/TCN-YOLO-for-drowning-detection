"""Read-only byte verification of indexed originals, local labels and staged YOLO images."""
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

O=Path('outputs/experiments/dual_v2')


def checksum(path):
    if not path.is_file():
        return None
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def inspect(r):
    p=Path(r['path'])
    h=checksum(p)
    if not h or h!=r['sha256']:
        return ('missing_image' if not h else 'changed_image',h)
    if p.parent.name=='images':
        labels=p.parents[1]/'labels'/(p.stem+'.txt')
        if not labels.is_file():
            return 'missing_labels',h
        boxes=[list(map(float,line.split())) for line in labels.read_text().splitlines() if line.strip()]
        if boxes!=[[0,*b] for b in r['boxes']]:
            return 'changed_labels',h
        return 'matching_boxes',h
    labels=p.parents[2]/'labels'/p.parent.name/(p.stem+'.txt')
    actual=checksum(labels)
    if actual is None or actual!=r['labels_sha256']:
        return ('missing_labels' if actual is None else 'changed_labels',h)
    return 'matching_pair',h


def main():
    rows=[json.loads(line) for line in (O/'originals.jsonl').read_text().splitlines()]
    photos=[r for r in rows if 'path' in r]
    videos={}
    for r in rows:
        if 'source_sha256' in r:
            p=Path(r['source'])
            if videos.setdefault(p,r['source_sha256'])!=r['source_sha256']:
                raise ValueError('multiple hashes for one video')
    staged=[Path(s) for s in (O/'unique_train.txt').read_text(encoding='utf-8-sig').splitlines()]
    counts=Counter()
    valid={}
    issues=[]
    with ThreadPoolExecutor(3) as pool:
        for r,(state,h) in zip(photos,pool.map(inspect,photos),strict=True):
            counts[state]+=1
            if state not in ('matching_pair','matching_boxes'):
                issues.append(dict(path=r['path'],issue=state))
            elif valid.setdefault(h,r.get('labels_sha256',r['boxes']))!=r.get('labels_sha256',r['boxes']):
                counts['conflicting_labels']+=1
                issues.append(dict(path=r['path'],issue='conflicting_labels'))
        known=set()
        for p,h in zip(videos,pool.map(checksum,videos),strict=True):
            if not h or h!=videos[p]:
                issues.append(dict(path=str(p),issue='missing_or_changed_source_video'))
            else:
                known.add(h)
        unique=Counter(pool.map(checksum,staged))
    missing=unique.pop(None,0)
    unlinked=[str(p) for p in staged if checksum(p) not in valid]
    (O/'unlinked_staged.txt').write_text(''.join(p+'\n' for p in unlinked),encoding='utf-8')
    result=dict(diagnostic_only=True,photo_rows=len(photos),photo_counts=dict(counts),
        unique_byte_matches=len(valid),video_paths=len(videos),verified_video_hashes=len(known),
        indexed_frames_of_verified_videos=sum(r.get('source_sha256') in known for r in rows),
        staged_unique=len(unique),staged_missing=missing,staged_repeats=sum(unique.values())-len(unique),
        staged_in_matching_pairs=len(set(unique)&set(valid)),unlinked_staged=len(unlinked),issues=len(issues),
        limitations='File hashes only. Video frame alignment, near duplicates, annotation correctness and rights remain unverified.')
    (O/'media_audit.json').write_text(json.dumps(result,indent=2))
    (O/'media_issues.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in issues))
    print(result)


if __name__=='__main__':
    main()
