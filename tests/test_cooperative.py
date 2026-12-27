import pytest
import torch

from drone_rescue.inference.cooperation import (
    ApproachGate, TrackGate, SignalGate, match_people, match_signals, route_heads,
)
from drone_rescue.temporal.tcn import WaterMotionTCN, load_tcn_checkpoint
from drone_rescue.tracking.geometry import Detection
from drone_rescue.tracking.tracker import TrackManager
from drone_rescue.training.paired import source_pairs, balanced_weights, rank_loss

BOX = (.25, .25, .5, .5)


def test_yolo_alone_cannot_create_action_risk_and_weak_boxes_expire():
    g = TrackGate(.18)
    for n in range(8):
        assert g.update(n / 10, BOX, .95, 0., 0.).risk == 0
    assert g.update(.8, BOX, .06, .98, .99).risk < .5
    g.update(.9, BOX, .06, .98, .99)
    assert g.update(1., BOX, .06, .98, .99).reason == "weak_only"
    assert g.update(1.5, BOX, .97, .99, .98).reason == "unconfirmed"


def test_support_requires_distinct_instants_and_repeated_matches():
    g = TrackGate(.18)
    for n in range(3):
        assert g.update(n / 10, BOX, .9, .95, .97, verified=False).risk == 0
    assert g.update(.3, BOX, .9, .95, .97, verified=True).risk == 0
    assert g.update(.4, BOX, .9, .95, .97, verified=True).risk > .9
    assert g.update(.5, BOX, .9, .05, .05, verified=True).risk <= .051
    with pytest.raises(ValueError):
        g.update(.5, BOX, .9, .1, .1)
    with pytest.raises(ValueError):
        g.update(.7, BOX, .9, float("nan"), .1)


def test_single_person_box_cannot_confirm_two_tracks():
    assert match_people({"a": BOX, "b": (.27, .27, .52, .52)}, [(BOX, .8)]) == {"a"}
    assert not match_people({"a": BOX}, [(BOX, .05)])


def test_pose_gate_only_boosts_supported_temporal_evidence():
    joints = [(0., 0., 0.)] * 17
    joints[5], joints[9] = (.5, .6, .8), (.5, .3, .9)
    assert match_signals({"a": BOX, "b": (.27, .27, .52, .52)}, [(BOX, joints)]) == {"a"}
    joints[9] = (.5, .3, .1)
    assert not match_signals({"a": BOX}, [(BOX, joints)])
    g = SignalGate()
    assert g.update(0., True, .5) == g.update(.1, True, .5) == .5
    assert g.update(.2, True, .5) > .5
    assert g.update(.3, True, 0.) == 0.
    assert g.update(.6, False, .5) == .5
    assert g.update(1.5, True, .5) == .5


def test_approach_penalty_tracks_direction_and_does_not_persist_after_loss():
    gate = ApproachGate()
    for i in range(8):
        x = .1 + .025 * i
        result = gate.update(i / 10, {"swimmer": (x, .1, x + .1, .2), "target": (.4, .1, .5, .2)})
    assert .59 < result["swimmer"] < 1 and result["target"] == 1
    assert gate.update(.8, {"swimmer": BOX})["swimmer"] == 1
    gate = ApproachGate()
    for i in range(8):
        x = .1 + .025 * i
        assert gate.update(i / 10, {"a": (x, .1, x+.1, .2), "b": (x+.3, .1, x+.4, .2)}) == {"a": 1, "b": 1}


def test_area_jump_does_not_inherit_identity():
    manager = TrackManager(min_hits=1, max_area_ratio=3.)
    first, = manager.update([Detection(0, BOX)], 0)
    tracks = manager.update([Detection(0, (.125, .125, .625, .625))], 1)
    assert len(tracks) == 2 and first.last_index == 0


def test_pairs_are_source_restricted_and_source_weights_sum_equally():
    groups = ["A", "A", "A", "B", "C"]
    labels = [1, 1, 0, 0, 1]
    assert source_pairs(groups, labels) == [([0, 1], [2])]
    weights = balanced_weights(groups, labels)
    assert weights.tolist() == pytest.approx([.25, .25, .5, .5, .5])
    z = torch.tensor([[0., 2.], [2., 0.]])
    assert rank_loss(z) < rank_loss(z.flip(0))


def test_scale_routing_is_continuous():
    s, a = (0., .5), (1., .9)
    assert route_heads(BOX, s, a) == s
    assert route_heads((0, 0, .01, .01), s, a) == a
    assert route_heads((0, 0, .055, .055), s, a) == pytest.approx((.5, .7))


def test_relative_checkpoint_removes_position_and_preserves_causality(tmp_path):
    net = WaterMotionTCN(feature_dim=32, hidden_dim=16, dilations=(1,)).eval()
    path = tmp_path / "motion.pt"
    torch.save(dict(state_dict=net.state_dict(), feature_dim=32, hidden_dim=16,
                    dilations=(1,), motion_transform="relative_water"), path)
    loaded, _ = load_tcn_checkpoint(path)
    x = torch.randn(2, 8, 32)
    before = net(x)[1]
    x[..., 30] += .6
    x[:, 5:, :] += 2.
    torch.testing.assert_close(before[:, :5], loaded(x)[1][:, :5])
