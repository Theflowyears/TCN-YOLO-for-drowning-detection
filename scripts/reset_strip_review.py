"""Record machine review of the 30 selected three-frame strips. Fail closed on changed inputs."""
from reset_semantic_candidates import ROOT,read,sha
from collections import Counter
import json

def main():
    strips=ROOT/'annotation/reset_strips'
    out=ROOT/'registry/reset_strip_review'
    out.mkdir(exist_ok=True)
    observations=read(strips/'index.json')
    ranges={'75131848':[0,40,80,148,188,228,303,455,693,765,806,866,956,1065],
        '50698758':[7828,7898,7938,8055,8118],'291532':[1415,2476,2916,3270,3500,3752],
        '537126':[4229,4277,4325],'612444':[6917,6968]}
    findings={
        '75131848':('exclude_from_water_behavior','Swim cap and goggles in front of interview backdrop, no swimming shown.'),
        '612444':('exclude_from_water_behavior','Seated on a deck chair outside pool.'),
        '537126':('hold_pool_edge','Upright in pool near edge, partial foreground person at start. No race action established.'),
        '291532':('hold_role','People in water with or without flotation vest. Assistance roles and event time unresolved.'),
        '50698758':('review_N06','One swimmer floating supine. Embedded instructions describe leaning back in water. Two camera views, one instructional source.')}
    if len(observations)!=sum(map(len,ranges.values())):raise ValueError('unexpected coverage')
    result=[]
    for r in observations:
        uid=r['video']
        idx=r['page']*5+r['row']-1
        if r['frames'][0]!=ranges[uid][idx]:raise ValueError('strip changed')
        page=strips/f"{uid}_{r['page']}.jpg"
        action,note=findings[uid]
        result.append(dict(**r,action=action,evidence_sha256=sha(page),evidence=page.name,
             inspected=[r['frames'][i] for i in (0,7,15)],observation=note,
             reviewer='automated_visual_sample',human_review=False,training=False,blind=False))
    summary=dict(windows=len(result),actions=Counter(r['action'] for r in result),approved=0)
    (out/'review.json').write_text(json.dumps(dict(summary=summary,rows=result),indent=2))
    print(summary)
if __name__=='__main__':main()
