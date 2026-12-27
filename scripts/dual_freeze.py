"""Freeze a reviewed test-only inference inventory. The truth file is never an input here."""
import argparse
import json
from pathlib import Path
import re
from dual_infer import read,sha,digest,verify
from prepare_dual import canonical,components
from run_dual import sources,check_blind
from drone_rescue.data.lineage import audit


TARGETS={
    'surface_map50':.60,'surface_ap30':.75,'aerial_map50':.75,'aerial_recall':.75,
    'surface_motion_balanced':.75,'aerial_motion_balanced':.75,
    'motion_auc':.80,'video_balanced':.75,
}


def prerequisites(cfg,registry,review):
    """Check reviewed component results and the new development ledger before unsealing."""
    if (review.get('reviewed') is not True or review.get('config')!=digest(cfg)
            or review.get('registry_sha256')!=sha(registry)):
        raise ValueError('unverified preflight evidence')
    for name,threshold in TARGETS.items():
        value=review.get('metrics',{}).get(name)
        if type(value) not in (float,int) or not threshold<=value<=1:
            raise ValueError('component target unmet: '+name)
    for name in ('surface','aerial'):
        drop=review['metrics'].get(name+'_prediction_drop')
        if type(drop) not in (float,int) or not -1<=drop<=.05:
            raise ValueError('unverified detection shift')
    if any(review.get(k) is not True for k in ('motion_heads_trained','parity_passed','tcn_contribution')):
        raise ValueError('missing component verification')
    if not review.get('development') or any(r.get('split')!='development' or
            not re.fullmatch('[0-9a-f]{64}',r.get('source_sha256','')) or not r.get('group')
            for r in review['development']):
        raise ValueError('missing development lineage')
    return review['development']


def verify_originals(rows):
    """An image digest is distinct from the SHA of its parent recording."""
    images={}
    frames={}
    for r in rows:
        if (not str(r.get('annotation_source') or '').strip() or r.get('auto_proposal')
                or str(r.get('role','')).casefold().startswith('auto_')):
            raise ValueError('unverified annotation source')
        if r['task']!='detector':
            continue
        image=r.get('image_sha256','')
        key=(r['source_sha256'].lower(),r['frame'])
        if not re.fullmatch('[a-f0-9]{64}',image):
            raise ValueError('missing image digest')
        if images.setdefault(image,key)!=key or frames.setdefault(key,image)!=image:
            raise ValueError('duplicate or conflicting training image')


def registration(cfg,registry,heldout,baseline,development):
    rows=[json.loads(s) for s in registry.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if not rows or any(r['split']!='train' for r in rows):
        raise ValueError('training registry required')
    all_rows=components(rows+[dict(r) for r in development]+[dict(r,split='test') for r in heldout])
    originals={(r['group'],r['source_sha256'].lower()) for r in rows}
    for r in all_rows:
        r['group']=r['canonical_group']
    verify_originals(rows)
    result=audit(rows,baseline)
    for task,floor in [('detector',16000),('supervised',14400),('self_supervised',125478)]:
        t=result['tasks'][task]
        t['target']=max(t['target'],floor)
        t['missing']=max(0,t['target']-t['total'])
    result['quotas_met']=all(not t['missing'] for t in result['tasks'].values())
    if not result['quotas_met']:
        raise ValueError('insufficient reviewed training frames')
    if result['overlap'] or any(n and k!='repeated_frame' for k,n in result['excluded'].items()):
        raise ValueError('unresolved exclusions in training registry')
    result['registry_sha256']=sha(registry)
    # Every project-trained checkpoint needs an independently reviewed model card.
    cards=cfg['training_cards']
    for branch in ('motion','semantic'):
        verify(cfg,branch)
        for name,w in cfg[branch].items():
            if name=='backbones':
                continue
            card=cards[w['sha256']]
            if card.get('reviewed') is not True:
                raise ValueError('missing checkpoint review')
            if name in ('detector','temporal','aerial') or not card.get('public_source'):
                if card.get('registry_sha256')!=sha(registry):
                    raise ValueError('unverified checkpoint origin')
    return result,[dict(group=g,source_sha256=h) for g,h in sorted(originals)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('config','manifest','heldout','registry','baseline-counts','baseline','out','review'):
        p.add_argument('--'+arg,required=True,type=Path)
    p.add_argument('--truth-sha256',required=True)
    a=p.parse_args()
    if not re.fullmatch('[a-f0-9]{64}',a.truth_sha256):
        p.error('expected a publisher truth SHA-256')
    cfg,heldout,counts,base=map(read,(a.config,a.heldout,a.baseline_counts,a.baseline))
    if cfg.get('diagnostic_only',True):
        p.error('diagnostic weights cannot enter formal evaluation')
    if not all(base.get(k) is True for k in ('lineage_verified','frozen')) or base.get('diagnostic_only',True):
        p.error('clean frozen B0 predictions required')
    if base.get('registry_sha256')!=sha(a.registry) or base.get('baseline')!=counts:
        p.error('B0 lineage mismatch')
    if any(r.get('view')!='aerial' for r in heldout):
        p.error('use separate reports for non-UAV sources')
    development=prerequisites(cfg,a.registry,read(a.review))
    quota,training=registration(cfg,a.registry,heldout,counts,development)
    items=sources(a.manifest,True)
    if [tuple(r[k] for k in ('video_sha256','start_frame','end_frame')) for r in items]!=[
            tuple(r[k] for k in ('video_sha256','start_frame','end_frame')) for r in base['rows']]:
        p.error('B0 intervals differ')
    plan=dict(reviewed=True,config=digest(cfg),inputs=digest(items),labels=a.truth_sha256,
              training=training,heldout=heldout,baseline=sha(a.baseline),counts=counts,quota=quota,
              registry=str(a.registry.resolve()),code=code_hash(),
              review=str(a.review.resolve()),review_sha256=sha(a.review))
    check_blind(plan,items,cfg)
    with a.out.open('x') as f:
        json.dump(plan,f,indent=2)


def code_hash():
    return digest({p.as_posix():sha(p) for root in ('src','scripts') for p in Path(root).rglob('*.py')})


if __name__=='__main__':
    main()
