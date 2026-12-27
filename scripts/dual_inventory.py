"""Report public-data shortfalls. Never admit weak labels as reviewed truth."""
import csv
import json
from collections import Counter
from pathlib import Path
import requests
from prepare_dual import V,O,read,sha


def seconds(s):
    h,m,t=map(float,s.split(':'))
    return h*3600+m*60+t


def main():
    refs=O/'public'
    refs.mkdir(exist_ok=True)
    def fetch(name,url):
        p=refs/name
        if not p.exists():
            res=requests.get(url,timeout=25)
            res.raise_for_status()
            p.write_bytes(res.content)
        return p
    base='https://api.github.com/repos/Z5cc/drowning-detection'
    repo=read(fetch('repo.json',base))
    rev=read(fetch('head.json',base+'/commits/master'))['sha']
    clips=fetch('datalist.csv',f'https://raw.githubusercontent.com/Z5cc/drowning-detection/{rev}/dataset_lifeguard/datalist.csv')
    rows=list(csv.reader(clips.read_text().splitlines()))
    local=[r for r in read(V.parent/'joint_1215/dvids_triage/inventory.json')['rows'] if r['bucket']=='blind_test_candidate']
    sources=dict(lifeguard=dict(rev=rev,repo=base,license_field=repo['license'],segments=len(rows),
        videos=len(set(r[0] for r in rows)),seconds=sum(seconds(r[2])-seconds(r[1]) for r in rows),
        status='rights unresolved, third-party source reconstruction, pool, roles incomplete'),
        dvids=dict(videos=len(local),seconds=sum(r['duration_sec'] for r in local),
        status='proposals only, no publisher role/event tracks'),
        umodh=dict(url='https://www.umod-h.com/dataset?id=164',status='unspecified license, underwater'),
        mobdrone=dict(url='https://zenodo.org/records/5996890',status='already used, no event truth'),
        seadronessee=dict(url='https://seadronessee.cs.uni-tuebingen.de/wacv23_SeaDronesSee_tracking',
        status='tracking labels, already used, no verified event intervals'))
    for key,url in {
        'coastal_tracking':'https://www.mdpi.com/2504-446X/10/2/146',
        'open_water_uav':'https://www.mdpi.com/2504-446x/10/5/374',
        'uav_localization':'https://arxiv.org/html/2604.18088v1',
    }.items():
        sources[key]=dict(url=url,checked='2026-12-16',accepted=0,
                          status='author request required per data availability statement, role/event coverage unverified')
    tracks=read(V/'drills_v6_clean_32d/auto_tracks_v6_clean.json')
    bad={r['sha256'] for r in tracks if r.get('auto_proposal') and r['label']==1}
    unverified=sum(r['source_sha256'] in bad and r['label']==1 for r in
                   map(json.loads,(O/'tracks.jsonl').read_text().splitlines()))
    files=[V.parent/'rescue_v2_1212/index/sources.jsonl',V.parent/'joint_1214/expanded/frames.jsonl']
    known=set()
    available={}
    with (O/'originals.jsonl').open('w') as out:
        for f in files:
            for r in map(json.loads,f.read_text().splitlines()):
                key=(r.get('clip',r['source']),r.get('frame',r.get('source_index')))
                if key in known:
                    continue
                known.add(key)
                if 'path' in r and Path(r['path']).is_file():
                    available[r['sha256']]=r['path']
                print(json.dumps(dict(r,reviewed=False,annotation_source=str(f))),file=out)
    report=dict(sources=sources,accepted_blind=0,blind_missing=dict(events=30,groups=10,seconds=18000),
                pending_originals=len(known),materialized_by_recorded_hash=len(available),
                unverified_positive_windows_from_proposal_sources=unverified,
                role_counts=Counter(r['role'] for r in tracks),
                training_review='no approved registry or clean baseline',approved_for_quota=0,
                provisional_missing=dict(detector=65403,supervised=14400,self_supervised=125478))
    (O/'gaps.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    main()
