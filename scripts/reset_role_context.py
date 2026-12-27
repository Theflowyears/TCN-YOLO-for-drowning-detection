"""Reconcile publisher context with unlabelled candidate windows. Never infer class from video caption."""
import json,hashlib
from reset_fragments import ROOT
from reset_batches import batch_files

CONTEXT={
    '537126':('170708-N-PK218-001','warrior_games_swim_competition','swimming_race_candidate'),
    '612444':('180709-A-WS466-388','german_armed_forces_proficiency_badge_swim_event','swimming_test_candidate'),
    '291532':('130524-G-HR856-001','rescue_swimmers_life_jacket_demonstration','N08_candidate'),
    '995548':('260203-A-CM201-9671','water_survival_swim_test','swimming_test_candidate')
}

def main():
    folder=ROOT/'registry/reset_semantic_candidates'
    dest=ROOT/'registry/reset_role_context'
    dest.mkdir(exist_ok=True)
    from reset_crop_audit import main as crop_audit
    crop_audit()
    def key(r):return r['source'],r['segment'],tuple(r['frames'])
    crops={key(r):r['fractions'] for r in map(json.loads,(ROOT/'registry/reset_crop_audit/windows.jsonl').read_text().splitlines())}
    observations=[]
    for uid,(virin,scene,review) in CONTEXT.items():
        file,=batch_files(ROOT/'acquisition',uid+'.json')
        meta=json.loads(file.read_text())
        if meta['virin']!=virin or not meta['rights'] or meta['blind']!=0 or meta['status']!='pending_review':raise ValueError(uid)
        for row in map(json.loads,(folder/'windows.jsonl').read_text().splitlines()):
            if row['video']!=uid:continue
            if row['source']!=meta['sha256'] or row['approved'] or row['role'] is not None:raise ValueError('input mismatch')
            fractions=crops[key(row)]
            issues=list(row['issues'])
            for scale,values in fractions.items():
                if any(values):issues.append('possible_other_person_'+scale)
            observations.append(dict(video=uid,source=meta['sha256'],publisher=meta['url'],virin=virin,
                publisher_scene=scene,review_queue=review,segment=row['segment'],start_pts=row['pts'][0],last_pts=row['pts'][-1],
                frames=row['frames'],issues=issues,role=None,label=None,approved=False,blind=False))
    (dest/'windows.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in observations))
    print('unresolved role only',sum(not r['issues'] for r in observations))
    print({k:sum(r['video']==k for r in observations) for k in CONTEXT})
if __name__=='__main__':main()
