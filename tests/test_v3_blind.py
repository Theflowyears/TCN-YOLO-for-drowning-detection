"""No real publisher truth. Exercise the one-shot protocol in a disposable directory."""
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import v3_blind as gate


def label():
    return dict(video_sha256='a'*64,start_frame=0,end_frame=100,annotation_source='publisher',
                roles_verified=True,background_verified=True,event_ids=['R1'],events=[[10,20]],
                event_targets=[[[10,[0,0,1,1]]]])


@pytest.mark.parametrize('change',[
    dict(annotation_source='human_verified'),dict(roles_verified=False),dict(background_verified=False),
    dict(event_ids=[' ']),dict(events=[],event_ids=[]),dict(auto_proposal=True)])
def test_require_independent_truth(change):
    with pytest.raises(ValueError):
        gate.truth([dict(label(),**change)],{'a'*64:'group'})


def test_duplicate_event_even_across_cameras():
    with pytest.raises(ValueError,match='repeated'):
        gate.truth([label(),dict(label(),video_sha256='b'*64,event_ids=[' r1 '])],
                   {'a'*64:'group','b'*64:'group'})


def test_intervals():
    gate.intervals([label(),dict(label(),start_frame=100,end_frame=120)])
    with pytest.raises(ValueError):
        gate.intervals([label(),dict(label(),start_frame=99,end_frame=120)])


def test_diagnostic_cannot_be_sealed():
    with pytest.raises(ValueError,match='research'):
        gate.check_candidate(gate.read(gate.CFG),{},'x')


def test_selection_replay_after_json_roundtrip(tmp_path):
    metrics=dict(matched_indices={i:i/10 for i in range(30)},rank=(1,2,3))
    gate.write(tmp_path/'trial',metrics)
    saved=gate.read(tmp_path/'trial')
    assert gate.selection_digest(metrics)==gate.digest(saved)
    metrics['matched_indices'][10]=0.
    assert gate.selection_digest(metrics)!=gate.digest(saved)


def test_marker_across_exports(tmp_path):
    gate.open_once(tmp_path,{'a'*64:'group'},'a','c'*64)
    for groups,h in [({'b'*64:'group'},'d'*64),({'a'*64:'other'},'d'*64),({'b'*64:'other'},'c'*64)]:
        with pytest.raises(ValueError,match='previously'):
            gate.open_once(tmp_path,groups,'b',h)


def test_separate_process_handoff(tmp_path,monkeypatch):
    monkeypatch.setattr(gate,'O',tmp_path)
    monkeypatch.setattr(gate,'code',lambda:'test')
    source=tmp_path/'example'
    source.write_bytes(b'test')
    h=gate.sha(source)
    item=dict(video=str(source),video_sha256=h,start_frame=0,end_frame=100)
    cfg=dict(policy={'solo':.85},diagnostic_only=False,tracking='K5')
    quota=dict(registry_sha256='r',quotas_met=False)
    seal=tmp_path/'seal'
    gate.write(seal,dict(code='test',config=cfg,items=[item],groups={h:'one'},rules=gate.RULES,environment=gate.runtime(),
                         quota=quota,baseline_config='b0',baseline_policy=cfg['policy'],partition='p',baseline={}))
    labels=tmp_path/'truth'
    gate.write(labels,[dict(label(),video_sha256=h)])
    r1=tmp_path/'inference'
    r2=tmp_path/'score'
    first=dict(custodian='fixture',audit_id='trial',phase='inference',access_isolated=True,
               labels=gate.sha(labels),freeze=gate.sha(seal))
    gate.write(r1,first)
    video=dict(item,fps=10,frame_count=100,evidence=[])
    def extract(cfg,k,items,*args,**kwargs):
        assert items==[item] and not labels.exists()
        return dict(rows=[video])
    monkeypatch.setattr(gate,'extract',extract)
    pending=tmp_path/'not_accessible'
    labels.rename(pending)
    folder=tmp_path/'pred'
    index=gate.predict(seal,r1,gate.sha(r1),folder,'cpu')
    pending.rename(labels)
    baseline=tmp_path/'control'
    gate.write(baseline,dict(diagnostic_only=False,frozen=True,reused_source=False,registry_sha256='r',
        partition_sha256='p',lineage_verified=True,baseline={},config_sha256='b0',policy=cfg['policy'],
        rows=[dict(video,graded=dict(events=[],observations=[]))]))
    gate.write(r2,dict(first,phase='score',inference_receipt=gate.sha(r1),
                      baseline_predictions=gate.sha(baseline),**index))
    args=(seal,r2,gate.sha(r2),r1,folder/'index.json',baseline,labels)
    raw=(folder/'joint.json').read_bytes()
    (folder/'joint.json').write_bytes(b'{}')
    with pytest.raises(ValueError,match='hash mismatch'):gate.evaluate(*args,tmp_path/'fail')
    assert not (tmp_path/'evaluation/opened').exists()
    (folder/'joint.json').write_bytes(raw)
    result=gate.evaluate(*args,tmp_path/'result')
    assert not result['passed']
    assert gate.read(tmp_path/'result')['disposition']=='regression_only'
    with pytest.raises(ValueError,match='previously'):gate.evaluate(*args,tmp_path/'second')


def test_synthetic_acceptance_math_only():
    # Test fixture only. No frozen files, no truth opening and no model claims.
    rows=[]
    labels=[]
    references=[]
    for i in range(10):
        h=f'{i:064x}'
        meta=dict(video_sha256=h,start_frame=0,end_frame=19000)
        box=[0.,0.,1.,1.]
        starts=[10,40,70]
        labels.append(dict(**meta,group=f'camera{i}',events=[[f,f+20] for f in starts],
                           event_targets=[[[f,box]] for f in starts]))
        obs=[dict(frame=f,track='a',box=box,verified=True,reason='supported',action=.95,risk=.95)
             for s in starts for f in (s,s+1)]
        events=[dict(level=k,track='a',event=str(f),frame=f+j) for f in starts
                for j,k in enumerate(('yellow','red'))]
        trace=dict(observations=obs,events=events)
        rows.append(dict(**meta,frame_count=19000,fps=10,graded=trace,motion_result=trace,semantic_result=trace))
        references.append(dict(rows[-1],graded=dict(trace,events=events[:4])))
    props=dict(policy=dict(solo=.85),baseline={'test':1},lineage_verified=True,frozen=True,
               diagnostic_only=False,reused_source=False,registry_sha256='x')
    quota=dict(quotas_met=True,registry_sha256='x',tasks=dict(test=dict(baseline=1)))
    r=gate.assessment(dict(props,rows=references),dict(props,rows=rows),labels,quota)
    assert r['blind_passed'] and r['positive_groups']==10
    assert r['comparison']['red_recall_difference']['ci_low']==pytest.approx(1/3)
    r=gate.assessment(dict(props,rows=rows),dict(props,rows=rows),labels,quota)
    assert 'red_recall_gain_not_proven' in r['blockers'] and not r['blind_passed']


def test_registry_rejects_different_person(tmp_path):
    path=tmp_path/'rows.jsonl'
    path.write_text('{"source_sha256":"h","frame":2,"group":"g","task":"supervised","track":7}')
    frozen=dict(sources=[dict(source_sha256='h',split='train',group='g')])
    with pytest.raises(ValueError,match='unverified supervised target'):
        gate.registry_rows(path,frozen,{('h','8',2):dict(masked=False)})
