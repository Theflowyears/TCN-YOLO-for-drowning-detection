from pathlib import Path
import sys
import json
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_dual as cli
from select_dual import rank
from paired_tracks import validate,spans
from train_dual import limit,subset
from prepare_dual import sha,canonical
from drone_rescue.inference.dual import cost,decide,associate


def test_registry_rejects_duplicate_content_and_proposals():
    from dual_freeze import verify_originals
    r=dict(annotation_source='publisher',source_sha256='a'*64,frame=3,task='detector',image_sha256='b'*64)
    verify_originals([r,r])
    for x in (dict(r,frame=4),dict(r,image_sha256='d'*64),dict(r,role='auto_drill_active')):
        with pytest.raises(ValueError):
            verify_originals([r,x])


def test_preflight_requires_all_metrics_and_development(tmp_path):
    from dual_freeze import prerequisites,TARGETS,registration
    registry=tmp_path/'registry.jsonl'
    registry.write_text(json.dumps(dict(split='train',group='source',source_sha256='b'*64)))
    cfg={'version':2}
    dev=dict(group='dev',source_sha256='a'*64,split='development')
    review=dict(config=cli.digest(cfg),registry_sha256=sha(registry),reviewed=True,
                development=[dev],metrics=dict(TARGETS,surface_prediction_drop=.05,aerial_prediction_drop=.04),
                motion_heads_trained=True,parity_passed=True,tcn_contribution=True)
    assert prerequisites(cfg,registry,review)==[dev]
    for k,v in [('motion_auc',.799),('video_balanced',True),('surface_prediction_drop',.051)]:
        with pytest.raises(ValueError):
            prerequisites(cfg,registry,dict(review,metrics=dict(review['metrics'],**{k:v})))
    with pytest.raises(ValueError,match='partition conflict'):
        registration(cfg,registry,[dict(group='new',source_sha256='c'*64,parent_sha256='a'*64)],{},[dev])


def test_event_diagnostic_respects_identity():
    from dual_attribution import explain
    samples=[dict(frame=i,time=i/10,box=[0,0,.3,.3],motion_id=i//4,track=str(i//4),
                  verified=True,action=.95,motion=.95,semantic_id=None,valid_semantic=False) for i in range(8)]
    row=dict(start_frame=0,group='a',video_sha256='test',graded=dict(observations=samples))
    result=explain(row,(0,8),[(0,[0,0,.3,.3]),(7,[0,0,.3,.3])],cli.DualPolicy())
    assert result['frame_counts']['high_motion']==8
    assert result['most_votes']['solo']==4
    assert result['diagnostic']=='too_few_same_target_votes'


def test_exposure_limits():
    g=['a']*500+[str(i) for i in range(10) for _ in range(20)]
    ids=limit(g)
    assert sum(g[i]=='a' for i in ids)<=.15*len(ids)
    with pytest.raises(ValueError):
        limit(['one']*10)


def test_packed_selection():
    data=dict(features=torch.arange(12).view(6,2),frame_y=torch.arange(6),
              lengths=torch.tensor([2,4]),groups=['a','b'])
    x=subset(data,[1],2)
    assert x['frame_y'].tolist()==[2,3,4,5]
    assert x['features'].shape==(4,2)
    assert x['groups']==['b']


def test_source_held_out():
    row=dict(canonical_group='dvids:921312',reviewed=True,license_ok=True,role='drill',
             split='train',view='aerial',label=1,source_sha256='q',detector_sha256='z')
    folds=dict(heldout_groups=['dvids:921312'],train_groups=['other'],train_sha256=['t'],detector_sha256='z')
    validate(row,folds)
    for r,f in [(dict(row,auto_proposal=True),folds),(row,dict(folds,train_sha256=['q'])),
                (row,dict(folds,train_groups=['dvids:okinawa_watercraft_2024']))]:
        with pytest.raises(ValueError):
            validate(r,f)
    assert canonical('malta_pool:01-DIVE_P001_FLY_S')==canonical('malta_surface:01-DIVE_P001_FLY_SIDE')


def test_gap_and_identity_split():
    rows=[dict(frame=n,det=[0,0,.2,.3],gt=[0,0,.2,.3],track_id=t) for n,t in
          [(0,'x'),(3,'x'),(6,'y'),(20,'y')]]
    assert list(map(len,spans(rows,30)))==[2,1,1]
    with pytest.raises(ValueError):
        list(spans(rows[::-1],30))


def test_budget_and_missing_baseline():
    level=dict(events=4,background_seconds=60,false_per_minute=0,false_alerts=0,hits=1,median_delay=.5,recall=.25)
    base=dict(red=level,yellow=level)
    assert rank(dict(base,red=dict(level,hits=4,false_per_minute=1)),base) is None
    assert rank(dict(base,red=dict(level,hits=4,duplicate=1)),base) is None
    reasons=cli.blockers(dict(metrics=dict(graded=base),shortfall=dict(groups=7)))
    assert {'missing_clean_baseline','yellow_recall','red_recall','diagnostic_only'}<=set(reasons)


def test_unpaired_video_is_yellow_only():
    obs=[dict(frame=i,time=i/10,box=(.2,.2,.3,.3),track='7',risk=.99,action=.99,
              valid_steps=16,confidence=.9,reason='supported') for i in range(15)]
    assert cost(obs[0],obs[2])>.55
    assert [e['level'] for e in decide(associate([],obs),10,15)['events']]==['yellow']
    assert [e['level'] for e in decide(associate([],obs),10,15,semantic_internal=True)['events']]==['yellow','red']


def test_blind_open_once(tmp_path,monkeypatch):
    monkeypatch.setattr(cli,'O',tmp_path)
    def write(name,obj):
        f=tmp_path/name
        f.write_text(json.dumps(obj))
        return f
    cfg=write('c.json',{'test':1})
    empty={'observations':[],'events':[]}
    row=dict(video_sha256='h',start_frame=0,end_frame=100,fps=10,frame_count=100,
             motion_result=empty,semantic_result=empty,graded=empty)
    pred=write('p.json',dict(config_sha256=cli.digest({'test':1}),mode='joint',rows=[row]))
    labels=write('l.json',[dict(video_sha256='h',end_frame=100,events=[],roles_verified=True,
                                verified_negative=True,annotation_source='publisher')])
    seal=write('s.json',dict(labels=sha(labels),predictions=sha(pred),groups={'h':'test'}))
    args=['run_dual','evaluate','--config',str(cfg),'--predictions',str(pred),'--labels',str(labels),
          '--seal',str(seal),'--out',str(tmp_path/'m.json')]
    monkeypatch.setattr(sys,'argv',args)
    cli.main()
    report=cli.read(tmp_path/'m.json')
    assert not report['formal_acceptance'] and report['shortfall']['seconds']==17990
    args[-1]=str(tmp_path/'m2.json')
    with pytest.raises(FileExistsError):
        cli.main()

