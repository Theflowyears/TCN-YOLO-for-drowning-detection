"""V3 crop review. Exclusions are tied to the reviewed snapshot, never ground truth."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
from v3_role_sources import DEST,REG,ROOT,candidates

TEACHER=ROOT/'annotation/teacher'
REPORT=ROOT/'annotation/role_contact/triage.json'
# Assistant review of first/middle/last stored observations, not a human signature.
REVIEWED={
    TEACHER/'automatic.json':'7c464f35b85bc3aa27304e25547d67e2296b950cc33a85f3192a4935452c35a5',
    REG/'identity_trace.jsonl':'8b25da4f82e4fb9c04c89042919f104f8e510f18d4610d54f621cb30c9d911bd',
    REG/'tracks.jsonl':'e48ca74219a2dffac8c35173be0741243dcc1c743a0f05ae22211468b0cf2936',
    TEACHER/'context.json':'4f1c75688f6dc2ad0da986b5b02dff2bf16aa680cb02d07220ba5a16d9b212ef',
    TEACHER/'dense/disposition.json':'ec65c40b0215476936b74633d5b895d71f31a5d0e46a4affbeaa254e6bb867cf',
    TEACHER/'dense/windows.json':'005084a7015ddd2751e8291fc1841b0d2f97f573c54f4f273e6b0d19f0666917',
}
REASONS={
    'aircraft_or_hoist':[116,117,118,121,195,196,198,200,201,206,210,288,289],
    'crew_or_cabin':[119,120,167,224,225,226],
    'boat_or_watercraft':[23,24,25,27,28,54,65,129,130,131,132,134,135,143,144,
                           123,124,149,150,151,152,153,284,285,287,292],
    'land_or_interview':[56,57,58,60,61,62,63,69,70,71,83,99,101,102,103,104,114,115,
                         122,142,145,154,165,269,282,283,290],
    'scene_or_subject_change':[26,33,64,111,133,155,156,157,160,207,209,211,220,286],
    'fixture_or_background':[146,148,204,208,228,230,231,232,233,234,235,236,237,238,239,
                             240,248,249,252,253,254,258,259,261,262,265,266,270,271,272,
                             273,274,275,276,277,278,279,280,291,296,297,298],
    'foreground_occlusion':[293,342,343,344],
    'underwater_or_mixed_view':[29,32,66,75,76,84,85,86,87,88,89,90,91,92,93,94,96,97,98,
                                106,107,128,158],
}


def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def decision(reason,narrow,wide,windows):
    if reason:
        return reason
    if any(w['state']=='reject_fixture' for w in windows):
        return 'fixture_screen'
    if narrow!=wide and {narrow,wide}&{'weak_positive','weak_negative'}:
        return 'scale_disagreement'
    if 'identity_conflict' in (narrow,wide):
        return 'identity_conflict'
    if 'role_conflict' in (narrow,wide):
        return 'role_conflict'
    if narrow==wide and narrow in ('weak_positive','weak_negative') and windows and all(
            w['state']=='weak_only' and w['geometry']=='geometry_only' for w in windows):
        return 'weak_diagnostic'
    return 'unresolved'


def build():
    if any(sha(p)!=h for p,h in REVIEWED.items()):
        raise ValueError('new source or crop batch needs fresh role review')
    reviews={str(k):reason for reason,ids in REASONS.items() for k in ids}
    if len(reviews)!=sum(map(len,REASONS.values())):
        raise ValueError('duplicate crop review')
    publisher={}
    for n,url in candidates().items():
        path=DEST/(n+'.json')
        meta=read(path)
        if meta['request']!=url or '/video/'+n+'/' not in meta['metadata']['url']:
            raise ValueError('misaligned publisher context')
        publisher[n]=dict(url=url,title=meta['metadata']['title'],description_sha256=hashlib.sha256(
            meta['metadata']['description'].encode()).hexdigest(),metadata_sha256=sha(path))
    narrow={r['track']:r for r in read(TEACHER/'automatic.json')['rows']}
    wide={r['track']:r for r in read(TEACHER/'context.json')['records']}
    tracks={r['id']:r for r in map(json.loads,(REG/'tracks.jsonl').read_text(encoding='utf8').splitlines())}
    windows=defaultdict(list)
    for w in read(TEACHER/'dense/disposition.json')['rows']:
        windows[w['track']].append(w)
    results=[]
    for trace in map(json.loads,(REG/'identity_trace.jsonl').read_text(encoding='utf8').splitlines()):
        k=trace['track']
        t=tracks[k]
        if t['origin']!='auto':
            continue
        h=t['source_sha256']
        a,b=narrow[k],wide[k]
        if (any(x['source_sha256']!=h for x in (trace,a,b)) or
            any(w['source']!=h for w in windows[k]) or
            sorted(w['window'] for w in windows[k])!=sorted(trace['windows'])):
            raise ValueError('misaligned track or window')
        reason=reviews.pop(k,None)
        n=Path(trace['source_file']).stem
        samples=[]
        if t['batch']!='R04':
            if n not in publisher or trace['source']!=publisher[n]['url'] or len(a['observations'])!=5:
                raise ValueError('incomplete publisher or image evidence')
            for x in a['observations'][::2]:
                if (x['track']!=k or x['source_sha256']!=h or
                    sha(TEACHER/'crops'/x['file'])!=x['sha256']):
                    raise ValueError('changed reviewed crop')
                samples.append({key:x[key] for key in ('frame','file','sha256')})
        result=decision(reason,a['state'],b['state'],windows[k])
        results.append(dict(track=k,source_sha256=h,source=n,view=t['view'],batch=t['batch'],
                            proposed_role=t['proposed_role'],narrow=a['state'],wide=b['state'],
                            sampled_crops=samples,window_ids=trace['windows'],reason=result,
                            crop_exclusion=bool(reason),allow_weak=result=='weak_diagnostic',
                            allow_supervised=False,allow_blind=False))
    if reviews or len(results)!=len(windows) or {r['track'] for r in results}!=set(windows):
        raise ValueError('incomplete review')
    counts={}
    for batch in ('R01','R02','R03','R04','all'):
        rows=[r for r in results if batch=='all' or r['batch']==batch]
        excluded=[r for r in rows if r['crop_exclusion']]
        counts[batch]=dict(tracks=len(rows),windows=sum(len(r['window_ids']) for r in rows),
                           crop_exclusions=len(excluded),excluded_windows=sum(len(r['window_ids']) for r in excluded),
                           reasons=dict(Counter(r['reason'] for r in rows)))
    return dict(diagnostic_only=True,code=sha(Path(__file__)),publisher=publisher,
                reviewed={p.as_posix():h for p,h in REVIEWED.items()},counts=counts,rows=results)


def filter_weak(approved,report):
    allowed={(r['source_sha256'],r['track']) for r in report['rows'] if r['allow_weak']}
    return {key:value for key,value in approved.items() if key[:2] in allowed}


def save():
    report=build()
    REPORT.parent.mkdir(exist_ok=True,parents=True)
    if REPORT.exists():
        if read(REPORT)!=report:
            raise ValueError('allocate new triage report for changed review')
    else:
        with REPORT.open('x',encoding='utf8') as fp:
            json.dump(report,fp,ensure_ascii=False,indent=2)
    print(json.dumps(report['counts'],ensure_ascii=False))


if __name__=='__main__':
    save()
