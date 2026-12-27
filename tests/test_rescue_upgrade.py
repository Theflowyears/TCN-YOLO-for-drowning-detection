import pytest

from drone_rescue.data.lineage import TASKS, audit
from drone_rescue.evaluation.graded import Policy, measure, transitions

BOX = [.2,.3,.4,.5]


def sample(i, verified=True, action=.98, reason=None, key="1"):
    return dict(track=key,frame=i,action=action,risk=action if verified else 0.,verified=verified,
                box=BOX,reason=reason or ("supported" if verified else "unverified_person"))


def test_suspect_not_confirmed_on_absent_reviewer():
    graded=transitions([sample(i,False) for i in range(15)],10,15)
    assert [(e["frame"],e["level"]) for e in graded["events"]]==[(1,"yellow")]
    assert graded["observations"][-1]["credit"]==0


def test_short_confirmed_burst_and_duplicate_suppression():
    g=transitions([sample(i) for i in range(18)],10,18)
    assert [(e["frame"],e["level"]) for e in g["events"]]==[(1,"yellow"),(3,"red")]
    assert len({e["event"] for e in g["events"]})==1


def test_dropout_and_lost_are_not_clear():
    g=transitions([sample(i, i!=2) for i in range(4)]+[sample(11)],10,12)
    assert [e["level"] for e in g["events"]]==["yellow","lost"]
    assert g["observations"][-1]["level"]=="tracking"
    assert g["observations"][-1]["credit"]==1


def test_normal_recovery():
    g=transitions([sample(i,action=.9 if i<3 else .05) for i in range(20)],10,20)
    assert [e["level"] for e in g["events"]]==["yellow","cleared"]


@pytest.mark.parametrize("fps",[10,20,30,60])
def test_sample_time_not_decoded_frame_count(fps):
    g=transitions([sample(i*fps//10) for i in range(7)],fps,fps)
    assert g["events"][1]["frame"]/fps==pytest.approx(.3)


def test_bad_time_duplicate_and_invalid_scores():
    for rows in [[sample(2),sample(2)],[sample(2),sample(1)],[sample(1,action=float("nan"))]]:
        with pytest.raises(ValueError):
            transitions(rows,10,5)
    with pytest.raises(ValueError):
        Policy(suspect=.99)


def test_concurrent_people_match_once_and_wrong_target_is_separate():
    g=transitions([sample(i) for i in range(4)],10,10)
    r=dict(fps=10,frame_count=10,events=[[0,5],[0,5]],
           event_targets=[[[0,BOX]],[[0,BOX]]],graded=g)
    assert measure([r],"red")["recall"]==.5
    assert measure([r],"red")["background_seconds"]==.5
    g["observations"][-1]["box"]=[.7,.7,.9,.9]
    assert measure([r],"red")["wrong_target"]==1


BASE={k:1 for k in TASKS}


def record(task="supervised",frame=1,**kwargs):
    row=dict(task=task,frame=frame,source_sha256="a"*64,group="session",split="train",
             reviewed=True,license="example",license_ok=True,annotated=True,track="x",label=1,
             role="drill",view="aerial",in_sequence=True,valid=True)
    return {**row,**kwargs}


def test_counts_frames_not_windows_crops_or_people():
    data=[record(),record(track="y"),record(),record("self_supervised")]
    result=audit(data,BASE)
    assert result["tasks"]["supervised"]["total"]==1
    assert result["tasks"]["self_supervised"]["total"]==0
    assert not result["quotas_met"]


def test_three_quotas_and_unknown_roles():
    data=[record(task,i+offset) for task,offset in zip(TASKS,(0,0,3)) for i in range(3)]
    assert audit(data,BASE)["quotas_met"]
    data[3]["role"]="proxy_float"
    assert not audit(data,BASE)["quotas_met"]


@pytest.mark.parametrize("change",[
    dict(group="renamed"),dict(source_sha256="b"*64),dict(group="new",source_sha256="b"*64,parent_sha256="a"*64),
])
def test_holdout_conflicts_even_for_unlabeled_frames(change):
    with pytest.raises(ValueError):
        audit([record("self_supervised"),record(split="test",**change)],BASE)


def test_ambiguous_invalid_or_duplicate_samples():
    with pytest.raises(ValueError):
        audit([record(),record(label=0)],BASE)
    with pytest.raises(ValueError):
        audit([record(publisher_split="test")],BASE)
    r=audit([record(valid=False),record(license_ok=False),record(synthetic=True),record(view="unknown")],BASE)
    assert r["tasks"]["supervised"]["total"]==0



def test_derived_and_unverified_empty_excluded():
    rows=[record('detector',annotated=False),record('detector',frame=2,annotated='false'),
          record('detector',frame=3,crop=True),record('detector',frame=4,parent_sha256='b'*64),
          record('detector',frame=5,annotated=False,verified_empty=True)]
    result=audit(rows,BASE)
    assert result['tasks']['detector']['total']==1
    assert result['excluded']=={'derived':2,'unlabeled_image':2}


def test_normalized_aliases_and_metadata():
    with pytest.raises(ValueError):
        audit([record(group='video:boat.mp4'),record(group='VIDEO:boat.MOV',source_sha256='b'*64,split='val')],BASE)
    with pytest.raises(ValueError):
        audit([record(publisher_split='Validation')],BASE)
    with pytest.raises(ValueError):
        audit([record(session_id='    ')],BASE)
    assert audit([record(role='Proxy_Float'),record(label=True)],BASE)['tasks']['supervised']['total']==0


def test_verified_threshold_never_confirms_on_its_own():
    policy=Policy(suspect=.8,verified_suspect=.5)
    g=transitions([sample(i,True,.6) for i in range(8)],10,10,policy)
    assert [e['level'] for e in g['events']]==['yellow']
    assert not transitions([sample(i,False,.6) for i in range(8)],10,10,policy)['events']
    with pytest.raises(ValueError):
        Policy(verified_suspect=.9)


def test_dwell_ends_on_escalation_and_lost():
    g=transitions([sample(i) for i in range(4)],10,15)
    r=dict(fps=10,frame_count=15,events=[],event_targets=[],graded=g)
    assert measure([r],'yellow')['track_seconds']==pytest.approx(.2)
    assert measure([r],'red')['track_seconds']==pytest.approx(.5)
    assert measure([r],'red')['notifications_per_hour']==pytest.approx(2400)


def test_review_only_swimmer_does_not_imply_distress_or_empty():
    from scripts.prepare_detector_review import swimmer_boxes,eligible
    assert swimmer_boxes('1 .3 .4 .2 .2\n0 .5 .5 .1 .2')==[[.5,.5,.1,.2]]
    item=dict(source_sha256='a'*64,license='example',source='test')
    assert eligible(item,{}) is None
    decision=dict(item,reviewed=True,distinct_original=True,group='sea',session_id='1',license_ok=True,boxes=[])
    with pytest.raises(ValueError):
        eligible(item,decision)
    row,label=eligible(item,dict(decision,verified_empty=True))
    assert row['verified_empty'] and not label
    with pytest.raises(ValueError):
        eligible(item,dict(decision,boxes=[[.01,.05,.2,.2]]))
    row,label=eligible(item,dict(decision,boxes=[[.5,.5,.1,.2]]))
    assert row['task']=='detector' and label.startswith('0 ') and 'label' not in row


def test_validation_only_and_event_pairing():
    from scripts.calibrate_graded import fit
    from scripts.assess_graded import compare
    with pytest.raises(ValueError):
        fit([dict(split='test')])
    g=transitions([sample(i) for i in range(4)],10,12)
    r=dict(fps=10,frame_count=12,start_frame=2,group='case',video_sha256='a'*64,
           events=[[0,5]],event_targets=[[[0,BOX]]],graded=g)
    data=dict(traces={'test':[r]},policy={'confirm':.92},diagnostic_only=True)
    result=compare(data,data,{'quotas_met':False})
    assert not result['eligible_for_research_review']
    assert result['event_pairs'][0]['candidate']['red_outcome']=='hit'
    assert result['median_paired_delay_change']==0.
    with pytest.raises(ValueError):
        compare(data,dict(data,traces={'test':[dict(r,group='other')]}),{})


def test_simultaneous_manifest_requires_target_tracks(tmp_path):
    import json
    from scripts.run_joint_video import read_manifest
    rows=[]
    for i in range(4):
        p=tmp_path/f'{i}.mp4'
        p.write_bytes(bytes([i]))
        rows.append(dict(video=p.name,split='val' if i<2 else 'test',group=str(i),
                         events=[[0,6],[1,5]] if i%2 else [],start_frame=0,end_frame=10,
                         event_targets=[[[0,BOX]],[[1,[.5,.5,.6,.6]]]] if i%2 else []))
    path=tmp_path/'manifest.json'
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        read_manifest(path)
    assert len(read_manifest(path,graded=True))==4
    rows[-1].pop('event_targets')
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        read_manifest(path,graded=True)


def test_simultaneous_match_uses_all_available_people():
    a,b=[.1,.1,.4,.4],[.3,.1,.6,.4]
    both=[.18,.1,.51,.4]
    g=dict(observations=[dict(frame=2,track='a',box=both),dict(frame=2,track='b',box=a)],
           events=[dict(frame=2,track=k,level='yellow',event=k) for k in ['a','b']])
    row=dict(fps=10,frame_count=10,events=[[0,6],[1,5]],event_targets=[[[0,a]],[[1,b]]],graded=g)
    assert measure([row],'yellow')['hits']==2
    g['events'].reverse()
    assert measure([row],'yellow')['hits']==2
    assert measure([row],'yellow')['background_seconds']==pytest.approx(.4)


def test_lineage_binds_checkpoint_manifest_and_heldout_rows(tmp_path):
    from drone_rescue.data.lineage import verify_run
    from hashlib import sha256
    import json
    registry=tmp_path/'frames.jsonl'
    rows=[record('detector'),record(),record('self_supervised',frame=5),
          record(split='test',group='blind',source_sha256='d'*64)]
    registry.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    digest=sha256(registry.read_bytes()).hexdigest()
    ckpt=tmp_path/'test.pt'
    ckpt.write_bytes(b'checkpoint')
    checkpoint=sha256(ckpt.read_bytes()).hexdigest()
    cfg=dict(manifest_sha256='m',detector=dict(sha256=checkpoint),lineage=dict(
        reviewed=True,registry_sha256=digest,baseline=BASE,
        weights=dict(detector=dict(sha256=checkpoint,registry_sha256=digest))))
    evaluation=[dict(split='test',group='blind',video_sha256='d'*64)]
    weights={'detector':ckpt}
    assert verify_run(cfg,registry,evaluation,weights,'m')==digest
    for data,manifest in [(evaluation,'changed'),([dict(evaluation[0],group='other')],'m')]:
        with pytest.raises(ValueError):
            verify_run(cfg,registry,data,weights,manifest)
    ckpt.write_bytes(b'changed')
    with pytest.raises(ValueError):
        verify_run(cfg,registry,evaluation,weights,'m')


def test_cross_track_duplicate_is_flagged_without_suppressing_or_inheriting_credit():
    observations=[sample(0,key='a'),sample(1,key='a')]
    for f in range(2,7):
        observations.extend([sample(f,key='a'),sample(f,key='b')])
    events=transitions(observations,10,7)['events']
    red=[e for e in events if e['level']=='red']
    assert [e['frame'] for e in red]==[3,5]
    assert red[1]['possible_duplicate_of']==red[0]['event']
    assert len([e for e in events if e['level']=='yellow'])==2


def test_history_propagates_holdout_through_alias_and_session(tmp_path):
    import json
    from hashlib import sha256
    from scripts.historical_holdouts import protection
    with pytest.raises(ValueError, match='empty'):
        protection(tmp_path)
    (tmp_path / 'clip.mp4').write_bytes(b'video')
    (tmp_path / 'manifest.json').write_text(json.dumps([
        dict(split='val', video='clip.mp4', group='recording'),
        dict(split='train', video='safe.mp4', group='other')]))
    tracks = [dict(group='other', path='safe.mp4', sha256='0'*64),
              dict(group='B', path='same-session.mp4', sha256='1'*64),
              dict(group='b', path='renamed.mp4', sha256=sha256(b'video').hexdigest()),
              dict(group='c', path='CLIP.mp4', sha256='3'*64),
              dict(group=' RECORDING ', path='export.mp4', sha256='4'*64)]
    result = protection(tmp_path, tracks)
    assert not result['missing']
    assert result['excluded'] == [1, 2, 3, 4]
    assert 'same-session' in result['blocked']['video']


def test_window_filter_preserves_ragged_feature_alignment():
    import torch
    from scripts.filter_motion_windows import select_windows
    data = dict(features=torch.arange(9).view(9, 1), frame_y=torch.arange(9),
                lengths=torch.tensor([3, 2, 4]), mask=torch.arange(4) < torch.tensor([[3], [2], [4]]),
                track_ids=['first', 'held', 'last'], groups=['A', 'B', 'A'],
                source_sha256=['d', 'e', 'd'], views=['surface']*3, splits=['train']*3,
                frame_ids=[[0, 1, 2], [3, 4], [5, 6, 7, 8]], labels=torch.tensor([1, 0, 1]),
                feature_profile='test', feature_dim=1, window=4)
    sources = [dict(group='A', sha256='d', label=1, view='surface')]
    kept = select_windows(data, sources)
    assert kept['track_ids'] == ['first', 'last']
    assert kept['features'].flatten().tolist() == kept['frame_y'].tolist() == [0, 1, 2, 5, 6, 7, 8]
    assert kept['mask'].sum(1).tolist() == kept['lengths'].tolist() == [3, 4]
    with pytest.raises(ValueError, match='no retained'):
        select_windows(data, [dict(sources[0], view='aerial')])
    with pytest.raises(ValueError, match='train windows'):
        select_windows(dict(data, splits=['train', 'test', 'train']), sources)
    with pytest.raises(ValueError, match='frame identities'):
        select_windows(dict(data, frame_ids=[[], [], []]), sources)


def test_video_partition_normalization_precedes_scoring(tmp_path):
    import json
    from scripts.run_joint_video import read_manifest
    (tmp_path / 'a.mp4').write_bytes(b'a')
    (tmp_path / 'b.mp4').write_bytes(b'b')
    manifest = tmp_path / 'split.json'
    manifest.write_text(json.dumps([
        dict(video='a.mp4', group=' Site-Anchorage ', split='val', events=[]),
        dict(video='b.mp4', group='site-anchorage', split='test', events=[])]))
    with pytest.raises(ValueError, match='crosses'):
        read_manifest(manifest)


def test_historical_alias_survives_new_batch_and_rejects_formal_training(tmp_path):
    import json
    from scripts.historical_holdouts import protection
    from scripts.run_frozen_cooperation import check_training_history
    (tmp_path / 'one.mp4').write_bytes(b'first recording')
    (tmp_path / 'eval.json').write_text(json.dumps([
        dict(split='test', video='one.mp4', group='single-id')]))
    catalog = tmp_path / 'maritime_pretraining'
    catalog.mkdir()
    (catalog / 'online_motion.json').write_text(json.dumps(dict(sources=[
        dict(video='one', group='session', sha256='a'*64),
        dict(video='two', group='session', sha256='b'*64)])))
    report = protection(tmp_path, [dict(path='renamed.mp4', group='other', sha256='b'*64)])
    assert report['excluded'] == [0]
    registry = tmp_path / 'records.jsonl'
    safe = dict(split='train', group='new', source_sha256='c'*64)
    registry.write_text(json.dumps(safe))
    check_training_history(registry, report['blocked'])
    for change in [dict(parent_sha256='B'*64), dict(group=' SESSION '), dict(source_sha256='a'*64)]:
        registry.write_text(json.dumps(dict(safe, **change)))
        with pytest.raises(ValueError, match='historical evaluation'):
            check_training_history(registry, report['blocked'])


def test_temporal_priority_needs_motion_and_current_person_review():
    from drone_rescue.inference.cooperation import make_track_gate, pose_adjusted_risk, SignalGate
    gate = make_track_gate(.18, .85)
    with pytest.raises(ValueError):
        gate.update(0, BOX, .9, .7, .7)
    signal = SignalGate()
    for i in range(6):
        decision = gate.update(i/10, BOX, .99, .02, .01, verified=True)
        assert pose_adjusted_risk(signal, i/10, True, decision, .85) < .03
    assert gate.update(.6, BOX, .99, 1., 1., verified=False).risk == 0
    assert gate.update(1.2, BOX, .99, 1., 1., verified=True).risk == 0
    weak = make_track_gate(.18, .85)
    for i in range(6):
        assert weak.update(i/10, BOX, .07, 1., 1., verified=True).risk == 0


def test_temporal_priority_softens_brief_drop_without_inventing_evidence():
    from drone_rescue.inference.cooperation import make_track_gate
    old, new = make_track_gate(.18), make_track_gate(.18, .85)
    for i in range(6):
        for gate in (old, new):
            gate.update(i/10, BOX, .85, .9, .9, verified=True)
    a,b = [gate.update(.6, BOX, .08, .55, .55, verified=True) for gate in (old, new)]
    assert a.risk < b.risk < .9
    assert new.update(.7, BOX, .08, .99, .99, verified=True).risk > 0
    assert new.update(.8, BOX, .08, .99, .99, verified=True).risk == 0
    with pytest.raises(ValueError):
        make_track_gate(.18, 1.1)


def test_training_phases_have_distinct_frame_ids_and_realtime_cadence(monkeypatch):
    from scripts import build_training_index as module
    monkeypatch.setattr(module, 'to_windows', lambda stream, window: [stream])
    streams = list(module.phase_windows(range(31), 16, 3))
    assert sorted(i for s in streams for i in s) == list(range(31))
    assert all(b-a == 3 for s in streams for a,b in zip(s,s[1:]))


def test_motion_ensemble_roundtrip_and_seed_guard(tmp_path):
    import torch
    from scripts.bundle_joint_heads import bundle
    from drone_rescue.temporal.tcn import TCNClassifier, load_tcn_checkpoint
    paths = []
    nets = []
    for seed in [42, 123]:
        torch.manual_seed(seed)
        net = TCNClassifier(feature_dim=32, dilations=(1,2)).eval()
        path = tmp_path/f'{seed}.pth'
        torch.save(dict(seed=seed, feature_dim=32, dilations=(1,2), feature_profile='local_flow_v1',
                        window=16, min_length=3, temperature=1., initial_sha256='a'*64,
                        features_sha256='b'*64, training_groups=['train'], motion_transform=None,
                        branch='surface', epochs=10, state_dict=net.state_dict()), path)
        paths.append(path)
        nets.append(net)
    target=tmp_path/'joined.pth'
    import scripts.bundle_joint_heads as script
    previous=script.ROOT
    try:
        script.ROOT=tmp_path
        with pytest.raises(ValueError,match='distinct seeds'):
            bundle([paths[0],paths[0]], target, 'surface')
        bundle(paths,target,'surface')
    finally:
        script.ROOT=previous
    model, meta=load_tcn_checkpoint(target)
    x=torch.randn(2,16,32)
    mask=torch.arange(16)<torch.tensor([[8],[16]])
    assert meta['seeds']==[42,123]
    with torch.inference_mode():
        a,b=[net(x,mask) for net in nets]
        for u,v,w in zip(a,b,model(x,mask),strict=True):
            torch.testing.assert_close((u+v)/2,w)

def test_dual_proposals_preserve_best_box_and_disjoint_people():
    from types import SimpleNamespace
    from drone_rescue.inference.joint import merge_person_proposals
    def detection(x, score, category=0):
        return SimpleNamespace(bbox=[x, 0, x + .2, .2], confidence=score, class_id=category)
    a, b, c = detection(0, .6), detection(.01, .8), detection(.5, .5)
    assert merge_person_proposals([a], [b,c]) == [b,c]
    assert merge_person_proposals([], []) == []
    with pytest.raises(ValueError):
        merge_person_proposals([a], [detection(0, .7, 1)])


@pytest.mark.parametrize("role", ["detector","review_weights"])
def test_dual_detector_must_be_distinct(role):
    from scripts.run_frozen_cooperation import load_weights
    config = {k:dict(sha256=k) for k in ("detector","review_weights")}
    config["secondary_detector"] = config[role]
    with pytest.raises(ValueError, match="duplicate detector"):
        load_weights(config)

def test_joint_policy_search_rejects_regression():
    from scripts.report_joint_priority import longer
    with pytest.raises(ValueError, match="development"):
        longer([dict(split="val"), dict(split="test")], Policy())


def test_joint_rank_respects_false_alarm_budget_and_missing_counters():
    from scripts.report_joint_priority import rank
    level = dict(hits=1, false_alerts=0, false_per_minute=0, median_delay=.3)
    good = dict(yellow=level,red=level)
    bad = dict(yellow=level,red=dict(level,hits=2,false_alerts=1,false_per_minute=1.5))
    assert rank(good) > rank(bad)

def test_repeated_pose_needs_verified_abnormal_motion_on_one_track():
    policy = Policy(raised_confirm=.65,raised_votes=4)
    def red(rows):
        return [e for e in transitions(rows,10,20,policy)["events"] if e["level"]=="red"]
    seq = [dict(sample(i,action=.75),raised=True) for i in range(4)]
    assert red(seq)[0]["reason"] == "raised_motion"
    assert not red(seq[:3])
    for change in (dict(verified=False),dict(action=.4),dict(risk=.4),dict(raised=False),
                   dict(track="another"),dict(frame=12)):
        assert not red(seq[:3]+[dict(seq[-1],**change)])
    assert not any(e["level"]=="red" for e in transitions(seq,10,20)["events"])
    with pytest.raises(ValueError):
        Policy(raised_votes=2)


def test_replay_js_includes_raised_motion_label():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "web-ui/js/replay.js").read_text(encoding="utf-8")
    assert "raised_motion:" in text


def test_resolve_review_scale_from_config():
    from scripts.run_frozen_cooperation import resolve_review_scale
    assert resolve_review_scale(None, {"review_scale": 3}, True) == 3
    assert resolve_review_scale(None, {}, False) is None
    assert resolve_review_scale(2, {"review_scale": 3}, False) == 2
    with pytest.raises(ValueError, match="differs from frozen"):
        resolve_review_scale(2, {"review_scale": 3}, True)


def test_parse_dilations():
    from scripts.pretrain_motion_tcn import parse_dilations
    assert parse_dilations("1,2,4") == (1, 2, 4)
    for bad in ("", "0,1", "-1,2", "a,b"):
        with pytest.raises(ValueError):
            parse_dilations(bad)


def test_paired_motion_temperature_calibration_and_smoothing(monkeypatch):
    import sys
    import torch
    from drone_rescue.temporal.tcn import TCNClassifier, WaterMotionTCN
    from scripts import train_paired_motion as mod

    net = TCNClassifier(feature_dim=32, dilations=(1, 2))
    enc = {"dilations": (1, 2), "state_dict": {k: v for k, v in net.state_dict().items()
                                               if k.startswith(("input_norm.", "projection.", "blocks."))}}
    x = torch.randn(12, 8, 32)
    mask = torch.ones(12, 8, dtype=torch.bool)
    lengths = torch.full((12,), 8)
    y = torch.tensor([1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0])
    frames = y[:, None].repeat(1, 8)
    single_pos = ["g1"] * 3 + ["g2"] * 3 + ["g1"] * 3 + ["g3"] * 3
    t_skip, method_skip = mod.calibrate_group_temperature(
        x, mask, frames, y, lengths, single_pos, enc,
        model_type=WaterMotionTCN, epochs=1, lr=1e-3, label_smoothing=0.02, seed=42, device="cpu",
    )
    assert t_skip == 1.0 and method_skip == "skipped_insufficient_groups"

    multi_pos = ["g1"] * 3 + ["g1"] * 3 + ["g2"] * 3 + ["g2"] * 3
    t_fit, method_fit = mod.calibrate_group_temperature(
        x, mask, frames, y, lengths, multi_pos, enc,
        model_type=WaterMotionTCN, epochs=1, lr=1e-3, label_smoothing=0.02, seed=42, device="cpu",
    )
    assert 0.5 <= t_fit <= 4.0 and method_fit == "group_oof_2fold"

    monkeypatch.setattr(sys, "argv", [
        "train_paired_motion.py", "--features", "a.pt", "--initial", "b.pth", "--out", "c.pth", "--label-smoothing", "0.6"
    ])
    with pytest.raises(SystemExit):
        mod.main()


def test_triage_local_dvids_disjoint_and_unreviewed(tmp_path):
    import numpy as np
    import cv2
    from hashlib import sha256
    from scripts.triage_local_dvids import TRAIN_CANDIDATES, BLIND_CANDIDATES, assign_bucket, inspect_video, render_html

    assert not (TRAIN_CANDIDATES & BLIND_CANDIDATES)
    assert len(TRAIN_CANDIDATES | BLIND_CANDIDATES) == 33
    assert assign_bucket("488294") == "train_candidate"
    assert assign_bucket("313385") == "blind_test_candidate"
    with pytest.raises(ValueError):
        assign_bucket("999999")

    clip = tmp_path / "488294.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(10):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    digest = sha256(clip.read_bytes()).hexdigest()
    row, thumbs = inspect_video(
        dict(path=str(clip), sha256=digest, source="https://www.dvidshub.net/video/488294/test", rights="public domain"),
        detector=None, thumb_count=3,
    )
    assert row["bucket"] == "train_candidate" and row["reviewed"] is False and row["auto_proposal"] is True
    assert len(thumbs) == 3 and "train_candidate" in render_html([(row, thumbs)])


def test_train_rescue_detector_game_safe_budget_and_validation(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace
    import torch
    from scripts import train_rescue_detector as mod

    log = tmp_path / "resources.log"
    budget = mod.Budget(log, 0.4, check_every=2, min_free_vram_gb=1.5)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (int(1.3 * 2**30), int(8 * 2**30)))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(mod.psutil, "virtual_memory", lambda: SimpleNamespace(available=int(8 * 2**30), total=int(32 * 2**30)))
    monkeypatch.setattr(mod.psutil, "cpu_percent", lambda: 15.0)
    monkeypatch.setattr(budget, "load", lambda: 55.0)
    monkeypatch.setattr(mod.time, "sleep", lambda _: None)
    budget(None)
    assert not log.exists()
    budget(None)
    assert "0.4" in log.read_text()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (int(0.9 * 2**30), int(8 * 2**30)))
    budget(None)
    budget(None)
    assert "0.25" in log.read_text()

    # Thermal throttle check and full-speed 99% GPU utilization at max_gpu_load=100
    slept = []
    monkeypatch.setattr(mod.time, "sleep", lambda s: slept.append(s))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (int(4.0 * 2**30), int(8 * 2**30)))
    hot_budget = mod.Budget(tmp_path / "hot.log", 1.0, check_every=1, max_gpu_load=100, max_gpu_temp=80)
    monkeypatch.setattr(hot_budget, "load", lambda: 99.0)
    hot_budget.last_temp = 70.0
    hot_budget(None)
    assert not slept
    hot_budget.last_temp = 82.0
    hot_budget(None)
    assert slept

    monkeypatch.setattr(sys, "argv", [
        "train_rescue_detector.py", "--data", "d.yaml", "--out", str(tmp_path / "out"),
        "--initial", "w.pt", "--vram-fraction", "0.95",
    ])
    with pytest.raises(SystemExit):
        mod.main()


def test_auto_audit_images_unanimity_and_clustering():
    from scripts.auto_audit_images import cluster_items, select_cluster_representatives, decide_image

    items = [
        dict(path="a1.jpg", source="seadronessee", matches=[["a2.jpg", 2]]),
        dict(path="a2.jpg", source="seadronessee", matches=[["a1.jpg", 2], ["a3.jpg", 3]]),
        dict(path="a3.jpg", source="seadronessee", matches=[]),
        dict(path="a4.jpg", source="seadronessee", matches=[["a3.jpg", 4]]),
        dict(path="b1.jpg", source="buoys", matches=[]),
    ]
    p2c, clusters = cluster_items(items)
    assert len({p2c[k] for k in ("a1.jpg", "a2.jpg", "a3.jpg", "a4.jpg")}) == 1
    assert p2c["b1.jpg"] != p2c["a1.jpg"]
    kept, skipped = select_cluster_representatives(clusters[p2c["a1.jpg"]])
    assert len(kept) == 2 and len(skipped) == 2

    empty_buoy = dict(path="b1.jpg", source="buoys", boxes=[])
    assert decide_image(empty_buoy, [[], [], []])[0] == "approved"
    assert decide_image(empty_buoy, [[], [((0.1, 0.1, 0.2, 0.2), 0.25)], []])[0] == "ambiguous"
    assert decide_image(empty_buoy, [[((0.1, 0.1, 0.2, 0.2), 0.15)], [], []])[1]["reason"] == "weak_person_signal"

    sds = dict(path="a1.jpg", source="seadronessee", boxes=[[0.5, 0.5, 0.1, 0.1]])
    assert decide_image(sds, [[((0.45, 0.45, 0.55, 0.55), 0.9)], [], []])[0] == "approved"
    extra = ((0.1, 0.1, 0.2, 0.2), 0.6)
    status, detail = decide_image(sds, [[extra], [extra], []])
    assert status == "ambiguous" and detail["reason"] == "possible_unlabeled_person"


def test_auto_annotate_tracks_isolation_and_roles():
    from scripts.auto_annotate_tracks import (
        enforce_blind_isolation, classify_view, classify_track_role, consensus_boxes,
    )
    from drone_rescue.tracking.geometry import Detection

    with pytest.raises(ValueError, match="blind test candidate"):
        enforce_blind_isolation([dict(path="data/external/dvids_water_rescue/313385.mp4")])
    enforce_blind_isolation([dict(path="data/external/dvids_water_rescue/488294.mp4")])

    assert classify_view({"is_malta": True, "source": "x"}, [(0.0, 0.0, 0.5, 0.5)]) == "aerial"
    assert classify_view({"source": "https://dvidshub.net/video/1/helicopter-rescue"}, [(0.0, 0.0, 0.5, 0.5)]) == "aerial"
    assert classify_view({"source": "https://dvidshub.net/video/1/pool-rescue"}, [(0.0, 0.0, 0.04, 0.04)]) == "aerial"
    assert classify_view({"source": "https://dvidshub.net/video/1/pool-rescue"}, [(0.0, 0.0, 0.2, 0.2)]) == "surface"

    assert classify_track_role({"approach_penalized": True, "net_displacement_scales": 0.5, "raised_ratio": 0.5, "flow_energy": 0.5}, {"source": "rescue"}) == ("control_rescuer", 0)
    assert classify_track_role({"approach_penalized": True, "net_displacement_scales": 0.5, "raised_ratio": 0.5, "flow_energy": 0.5}, {"source": "rescue"}, strict_rescuer=True) == ("ambiguous", None)
    assert classify_track_role({"approach_penalized": True, "net_displacement_scales": 1.5, "raised_ratio": 0.0, "flow_energy": 0.2}, {"source": "rescue"}, strict_rescuer=True) == ("control_rescuer", 0)
    assert classify_track_role({"approach_penalized": False, "net_displacement_scales": 0.4, "raised_ratio": 0.0, "flow_energy": 0.25}, {"source": "uscg-air-crew-life-saving"}, view="aerial", strict_rescuer=True) == ("auto_drill_active", 1)
    assert classify_track_role({"approach_penalized": False, "net_displacement_scales": 0.4, "raised_ratio": 0.4, "flow_energy": 0.1}, {"source": "water-rescue-drill"}) == ("auto_drill_active", 1)
    assert classify_track_role({"approach_penalized": False, "net_displacement_scales": 2.5, "raised_ratio": 0.0, "flow_energy": 0.2}, {"source": "water-rescue-drill"}) == ("control_swim", 0)

    a = [Detection(0, (0.1, 0.1, 0.3, 0.3), 0.7)]
    b = [Detection(0, (0.11, 0.11, 0.29, 0.29), 0.6)]
    assert len(consensus_boxes(a, b)) == 1
    assert consensus_boxes(a, []) is None


def test_multimodal_108_descriptors_causality_and_ssl_transfer(tmp_path):
    import numpy as np
    import torch
    from drone_rescue.temporal.motion import pose_descriptor, project_appearance, MULTIMODAL_DIM
    from drone_rescue.temporal.tcn import TCNClassifier, WaterMotionTCN, load_tcn_checkpoint
    from scripts.train_paired_motion import _load_encoder_weights

    assert pose_descriptor((0.1, 0.1, 0.3, 0.5), None).tolist() == [0.0] * 12
    joints = [(0.2, 0.15, 0.9)] * 17
    joints[5] = (0.15, 0.25, 0.9)
    joints[9] = (0.15, 0.18, 0.9)
    desc = pose_descriptor((0.1, 0.1, 0.3, 0.5), joints)
    assert desc.shape == (12,) and desc[0] > 0 and desc[10] == 1.0 and desc[11] == 1.0

    v = np.arange(1280, dtype=np.float32)
    proj = project_appearance(v)
    assert proj.shape == (64,) and np.linalg.norm(proj) == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(proj, project_appearance(v))

    enc = TCNClassifier(feature_dim=32, dilations=(1, 2))
    net = WaterMotionTCN(feature_dim=MULTIMODAL_DIM, dilations=(1, 2)).eval()
    _load_encoder_weights(net, enc.state_dict())
    ckpt = tmp_path / "mm108.pth"
    torch.save(dict(state_dict=net.state_dict(), feature_dim=MULTIMODAL_DIM, dilations=(1, 2),
                    motion_transform="relative_water"), ckpt)
    loaded, _ = load_tcn_checkpoint(ckpt)
    x = torch.randn(2, 10, MULTIMODAL_DIM)
    before = net(x)[1]
    x[..., 30] += 0.5
    x[:, 6:, :] += 1.5
    torch.testing.assert_close(before[:, :6], loaded(x)[1][:, :6])


def test_eval_tcn_group_oof_no_leakage_and_metrics(tmp_path):
    import torch
    from drone_rescue.temporal.motion import MOTION_PROFILE
    from drone_rescue.temporal.tcn import TCNClassifier
    from scripts.eval_tcn_group_oof import assign_group_folds, compute_binary_metrics, evaluate_group_oof

    m = compute_binary_metrics([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert m["balanced_accuracy"] == 1.0 and m["roc_auc"] == 1.0

    groups = ["g1"] * 4 + ["g2"] * 4 + ["g3"] * 4
    labels = [1, 1, 0, 0] * 3
    fold_of, k = assign_group_folds(groups, labels, 3)
    assert k == 3 and len(set(fold_of.values())) == 3

    enc = TCNClassifier(feature_dim=32, dilations=(1, 2))
    enc_p = tmp_path / "enc.pth"
    torch.save(dict(state_dict=enc.state_dict(), feature_profile=MOTION_PROFILE, dilations=(1, 2), source_groups=["g1"]), enc_p)

    # Synthetic 3 groups with opposite signs for pos vs neg
    n, t = 24, 10
    x = torch.zeros(n, t, 32)
    y = torch.tensor([1, 1, 0, 0] * 6)
    g = [f"g{(i // 8) + 1}" for i in range(n)]
    x[y == 1, :, 4:8] = 1.0
    x[y == 0, :, 4:8] = 0.0
    feats_p = tmp_path / "feats.pt"
    torch.save(dict(
        features=x.reshape(-1, 32), mask=torch.ones(n, t, dtype=torch.bool),
        labels=y, frame_y=y.repeat_interleave(t), lengths=torch.full((n,), t),
        groups=g, views=["surface"] * n, splits=["train"] * n, feature_profile=MOTION_PROFILE,
    ), feats_p)

    rep = evaluate_group_oof(feats_p, enc_p, branch="surface", relative=True, folds=3, epochs=2, seeds=(42,), device="cpu")
    assert rep["folds"] == 3 and set(rep["per_group"]) == {"g1", "g2", "g3"}
    assert 0.0 <= rep["overall"]["balanced_accuracy"] <= 1.0
    for f in rep["fold_details"]:
        assert set(f["val_groups"]) <= {"g1", "g2", "g3"}
    rep_reg = evaluate_group_oof(
        feats_p, enc_p, branch="surface", relative=True, folds=3, epochs=2, seeds=(42,), device="cpu",
        weight_decay=0.05, dropout=0.25, pos_weight=1.5, steps_per_epoch=4, cos_lr=True, modality_dropout=0.2,
        feature_noise=0.03, time_mask=0.15, group_balanced=True, calibrate_bias=True,
    )
    assert rep_reg["folds"] == 3 and rep_reg["overall"]["roc_auc"] >= 0.0

    from scripts.train_paired_motion import apply_logit_bias, fit_logit_bias
    bias = fit_logit_bias([-2.0, -1.5, -0.8, -0.4], [0, 0, 1, 1])
    assert bias > 0.0
    t_net = TCNClassifier(feature_dim=32, dilations=(1, 2)).eval()
    sample_x = torch.randn(2, 6, 32)
    with torch.inference_mode():
        before_logits, _ = t_net(sample_x)
        apply_logit_bias(t_net, bias)
        after_logits, _ = t_net(sample_x)
    assert after_logits.shape == (2, 2)
    torch.testing.assert_close(after_logits[:, 1] - after_logits[:, 0], (before_logits[:, 1] - before_logits[:, 0]) + bias)


def test_init_person_detector_preserves_coco_person_head(tmp_path):
    from pathlib import Path
    import torch
    from ultralytics import YOLO
    from scripts.init_person_detector import build_person_1class_checkpoint

    src = Path("weights/pretrained/yolo11m.pt")
    if not src.exists():
        pytest.skip("yolo11m.pt not present")
    out = tmp_path / "yolo11m_p1.pt"
    info = build_person_1class_checkpoint(src, out, class_name="Person")
    assert len(info["sliced"]) == 3
    m80 = YOLO(str(src)).model.float().eval()
    m1 = YOLO(str(out)).model.float().eval()
    assert m1.names == {0: "Person"}
    x = torch.rand(1, 3, 128, 128)
    with torch.inference_mode():
        y80 = m80(x)[0]
        y1 = m1(x)[0]
    torch.testing.assert_close(y1[:, :5, :], y80[:, :5, :], atol=1e-4, rtol=1e-4)


def test_init_person_detector_slices_yolo26_one2one_head(tmp_path):
    import torch
    from ultralytics import YOLO
    from scripts.init_person_detector import build_person_1class_checkpoint

    src = tmp_path / "yolo26m_raw.pt"
    raw_model = YOLO("yolo26m.yaml").model.float().eval()
    torch.save({"model": raw_model}, src)
    out = tmp_path / "yolo26m_p1.pt"
    info = build_person_1class_checkpoint(src, out, class_name="Person")
    assert len(info["sliced"]) == 6
    assert any(k.startswith("one2one_cv3.") for k in info["sliced"])
    m80 = YOLO(str(src)).model.float().eval()
    m1 = YOLO(str(out)).model.float().eval()
    assert m1.names == {0: "Person"}
    x = torch.rand(1, 3, 128, 128)
    with torch.inference_mode():
        y80 = m80(x)[0]
        y1 = m1(x)[0]
    # End2end YOLO26 inference output shape is (B, max_det, 6): [x1, y1, x2, y2, conf, cls]
    # OR raw/one2one scores match class-0 where cls == 0; check raw cv3/one2one_cv3 branch parity too
    d80, d1 = m80.model[-1], m1.model[-1]
    for s in range(len(d80.cv3)):
        torch.testing.assert_close(d1.cv3[s][-1].weight, d80.cv3[s][-1].weight[:1])
        torch.testing.assert_close(d1.one2one_cv3[s][-1].weight, d80.one2one_cv3[s][-1].weight[:1])
    if y80.ndim == 3 and y80.shape[-1] == 6:
        assert y1.shape == y80.shape


def test_water_motion_kin_causality_and_roundtrip(tmp_path):
    import torch
    from drone_rescue.temporal.tcn import WaterMotionKinTCN, load_tcn_checkpoint

    net = WaterMotionKinTCN(feature_dim=32, dilations=(1, 2)).eval()
    x_straight = torch.zeros(1, 10, 32)
    x_straight[0, :, 24] = 0.02
    x_straight[0, :, 31] = 3.0
    x_osc = torch.zeros(1, 10, 32)
    x_osc[0, 0::2, 24] = 0.02
    x_osc[0, 1::2, 24] = -0.02
    x_osc[0, :, 31] = 3.0
    with torch.inference_mode():
        w_s, f_s = net(x_straight)
        w_o, _ = net(x_osc)
        x_future = x_straight.clone()
        x_future[:, 6:, :] += 0.5
        _, f_fut = net(x_future)
    assert not torch.allclose(w_s, w_o)
    torch.testing.assert_close(f_s[:, :6], f_fut[:, :6])

    ckpt = tmp_path / "kin.pth"
    torch.save(dict(state_dict=net.state_dict(), feature_dim=32, dilations=(1, 2),
                    motion_transform="relative_water_kin"), ckpt)
    loaded, meta = load_tcn_checkpoint(ckpt)
    assert isinstance(loaded, WaterMotionKinTCN) and meta["motion_transform"] == "relative_water_kin"
    with torch.inference_mode():
        torch.testing.assert_close(loaded(x_straight)[0], w_s)

    # Compact no-initial + no-perturb OOF & MotionEnsemble save/load roundtrip
    from drone_rescue.temporal.motion import MOTION_PROFILE
    from drone_rescue.temporal.tcn import MotionEnsemble
    from scripts.eval_tcn_group_oof import evaluate_group_oof
    from scripts.train_paired_motion import main as train_main

    n, t = 24, 10
    fx = torch.zeros(n, t, 32)
    fy = torch.tensor([1, 1, 0, 0] * 6)
    fg = [f"g{(i // 8) + 1}" for i in range(n)]
    fx[fy == 1, :, 24] = 0.002
    fx[fy == 0, :, 24] = 0.03
    fx[:, :, 31] = 3.0
    feats_p = tmp_path / "compact_feats.pt"
    torch.save(dict(
        features=fx.reshape(-1, 32), mask=torch.ones(n, t, dtype=torch.bool),
        labels=fy, frame_y=fy.repeat_interleave(t), lengths=torch.full((n,), t),
        groups=fg, views=["surface"] * n, splits=["train"] * n, feature_profile=MOTION_PROFILE,
    ), feats_p)
    rep = evaluate_group_oof(
        feats_p, None, branch="surface", relative_kin=True, folds=3, epochs=3,
        seeds=(42,), device="cpu", hidden_dim=32, layers=2, no_perturb=True, cos_lr=True,
    )
    assert rep["folds"] == 3 and rep["overall"]["roc_auc"] >= 0.0

    ens_out = tmp_path / "ens.pth"
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr("sys.argv", [
            "train_paired_motion.py", "--features", str(feats_p), "--no-initial",
            "--out", str(ens_out), "--branch", "surface", "--relative-kin",
            "--hidden-dim", "32", "--layers", "2", "--no-perturb",
            "--epochs", "2", "--ensemble-seeds", "42,1337", "--device", "cpu",
        ])
        train_main()
    finally:
        monkeypatch.undo()
    ens_model, ens_meta = load_tcn_checkpoint(ens_out)
    assert isinstance(ens_model, MotionEnsemble)
    assert ens_meta["ensemble_size"] == 2 and ens_meta["hidden_dim"] == 32 and ens_meta["layers"] == 2
    assert len(ens_meta["member_sha256"]) == 2
    assert set(ens_meta["training_groups"]) == {"g1", "g2", "g3"}


def test_water_motion_std_kin_tcn_and_ensemble_roundtrip(tmp_path):
    import torch
    from drone_rescue.temporal.motion import MOTION_PROFILE
    from drone_rescue.temporal.tcn import MotionEnsemble, WaterMotionStdKinTCN, load_tcn_checkpoint
    from scripts.eval_tcn_group_oof import evaluate_group_oof
    from scripts.train_paired_motion import main as train_main

    n, t = 24, 10
    fx = torch.zeros(n, t, 32)
    fy = torch.tensor([1, 1, 0, 0] * 6)
    fg = [f"g{(i // 8) + 1}" for i in range(n)]
    fx[fy == 1, :, 24] = 0.002
    fx[fy == 0, :, 24] = 0.03
    fx[:, :, 31] = 3.0
    mask = torch.ones(n, t, dtype=torch.bool)
    mask[0, -2:] = False

    net = WaterMotionStdKinTCN(feature_dim=32, hidden_dim=16, layers=2, dilations=(1, 2))
    net.fit_feature_norm(fx, mask)
    net.eval()
    with torch.inference_mode():
        w_out, f_out = net(fx, mask)
        fx_future = fx.clone()
        fx_future[:, 6:, :] += 0.5
        _, f_fut = net(fx_future, mask)
    assert w_out.shape == (n, 2) and f_out.shape == (n, t, 2)
    assert torch.allclose(f_out[0, -2:, :], torch.zeros(2, 2))
    torch.testing.assert_close(f_out[1:, :6], f_fut[1:, :6])

    feats_p = tmp_path / "std_kin_feats.pt"
    torch.save(dict(
        features=fx[mask], mask=mask,
        labels=fy, frame_y=fy.unsqueeze(1).expand(n, t)[mask], lengths=mask.sum(1),
        groups=fg, views=["surface"] * n, splits=["train"] * n, feature_profile=MOTION_PROFILE,
    ), feats_p)
    rep = evaluate_group_oof(
        feats_p, None, branch="surface", relative_kin_std=True, folds=3, epochs=3,
        seeds=(42,), device="cpu", hidden_dim=16, layers=2, no_perturb=True, cos_lr=True,
    )
    assert rep["folds"] == 3 and rep["overall"]["roc_auc"] >= 0.0

    ens_out = tmp_path / "std_ens.pth"
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr("sys.argv", [
            "train_paired_motion.py", "--features", str(feats_p), "--no-initial",
            "--out", str(ens_out), "--branch", "surface", "--relative-kin-std",
            "--hidden-dim", "16", "--layers", "2", "--no-perturb",
            "--epochs", "2", "--ensemble-seeds", "42,1337", "--device", "cpu",
        ])
        train_main()
    finally:
        monkeypatch.undo()
    ens_model, ens_meta = load_tcn_checkpoint(ens_out)
    assert isinstance(ens_model, MotionEnsemble)
    assert ens_meta["motion_transform"] == "relative_water_kin_std"
    with torch.inference_mode():
        expected_w, _ = ens_model(fx, mask)
        reloaded, _ = load_tcn_checkpoint(ens_out)
        actual_w, _ = reloaded(fx, mask)
    torch.testing.assert_close(actual_w, expected_w, atol=1e-5, rtol=1e-5)


def test_train_motion_net_no_perturb_trains_frame_head_and_clamps_temp():
    import torch
    from drone_rescue.temporal.tcn import WaterMotionStdKinTCN
    from scripts.train_paired_motion import _train_motion_net, calibrate_group_temperature_and_bias

    n, t = 24, 10
    fx = torch.zeros(n, t, 32)
    fy = torch.tensor([1, 1, 0, 0] * 6)
    fg = [f"g{(i // 4) + 1}" for i in range(n)]
    fx[fy == 1, :, 24] = 0.002
    fx[fy == 0, :, 24] = 0.03
    fx[:, :, 31] = 3.0
    mask = torch.ones(n, t, dtype=torch.bool)
    frames = fy.unsqueeze(1).expand(n, t)
    lengths = mask.sum(1)

    torch.manual_seed(7)
    init_net = WaterMotionStdKinTCN(feature_dim=32, hidden_dim=16, layers=2, dilations=(1, 2), dropout=0.35)
    init_fh = init_net.frame_head.weight.detach().clone()
    init_fs = init_net.frame_skip.weight.detach().clone()

    trained, _, _ = _train_motion_net(
        fx, mask, frames, fy, lengths, fg, None,
        model_type=WaterMotionStdKinTCN, epochs=2, lr=1e-3, label_smoothing=0.05,
        seed=7, device="cpu", hidden_dim=16, layers=2, no_perturb=True,
    )
    assert (trained.frame_head.weight.detach() - init_fh).abs().max().item() > 1e-4
    assert (trained.frame_skip.weight.detach() - init_fs).abs().max().item() > 1e-4

    fitted_t, _, method = calibrate_group_temperature_and_bias(
        fx, mask, frames, fy, lengths, fg, None,
        model_type=WaterMotionStdKinTCN, epochs=2, lr=1e-3, label_smoothing=0.05,
        seed=7, device="cpu", hidden_dim=16, layers=2, no_perturb=True,
    )
    assert method.startswith("group_oof_")
    assert 1.0 <= fitted_t <= 4.0


def test_video_clip_classifier_dual_head_and_checkpoint_roundtrip(tmp_path):
    import torch
    from drone_rescue.temporal.tcn import load_tcn_checkpoint
    from drone_rescue.temporal.video_clip import (
        VIDEO_CLIP_DIM, VIDEO_CLIP_PROFILE, VideoClipClassifier, filter_vessel_verified,
    )

    clf = VideoClipClassifier(feature_dim=VIDEO_CLIP_DIM)
    with torch.no_grad():
        clf.head.weight.zero_()
        clf.head.bias.fill_(1.0)
        clf.logit_bias.fill_(0.5)

    x = torch.zeros(2, 3, VIDEO_CLIP_DIM)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    w_logits, f_logits = clf(x, mask)
    assert w_logits.shape == (2, 2)
    assert f_logits.shape == (2, 3, 2)
    assert float(f_logits[0, 2].detach().abs().max()) == 0.0
    p_expected = torch.sigmoid(torch.tensor(1.5))
    assert w_logits.softmax(-1)[0, 1].item() == pytest.approx(float(p_expected), abs=1e-5)

    ckpt_path = tmp_path / "video_head.pth"
    meta = dict(
        feature_profile=VIDEO_CLIP_PROFILE,
        feature_dim=VIDEO_CLIP_DIM,
        window=16,
        min_length=3,
        dilations=(1,),
        motion_transform=VIDEO_CLIP_PROFILE,
        temperature=1.0,
        branch="surface",
        training_groups=["dvids:clean_demo"],
    )
    torch.save(dict(meta, state_dict=clf.state_dict()), ckpt_path)
    loaded, loaded_meta = load_tcn_checkpoint(ckpt_path, device="cpu")
    assert loaded_meta["feature_profile"] == VIDEO_CLIP_PROFILE
    w2, f2 = loaded(x, mask)
    torch.testing.assert_close(w2, w_logits)
    torch.testing.assert_close(f2, f_logits)

    boxes = {
        "crew": (0.10, 0.10, 0.20, 0.30),
        "swimmer": (0.60, 0.60, 0.75, 0.75),
    }
    kept = filter_vessel_verified(boxes, {"crew", "swimmer"}, [(0.05, 0.05, 0.40, 0.40)], overlap_threshold=0.45)
    assert kept == {"swimmer"}


def test_crop_square_rgb_valid_and_degenerate():
    import numpy as np
    from drone_rescue.temporal.video_clip import crop_square_rgb

    img = np.zeros((120, 160, 3), dtype=np.uint8)
    patch = crop_square_rgb(img, (0.2, 0.2, 0.5, 0.5), scale=1.65, out_size=112)
    assert patch is not None and patch.shape == (112, 112, 3)
    assert crop_square_rgb(img, (0.5, 0.5, 0.5, 0.7), scale=1.65, out_size=112) is None

