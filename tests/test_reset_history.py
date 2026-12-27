from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from reset_history import check_join, counts, route, unique


def test_role_never_inferred_from_geometry():
    role = dict(crop_exclusion=False, narrow="weak_person_evidence", wide="role_conflict")
    assert route("auto_unreviewed", "role_or_person_unconfirmed", role) == "resolve_role"
    role["narrow"] = "competing_people"
    assert route("auto_unreviewed", "role_or_person_unconfirmed", role) == "resolve_person"
    assert route("auto_unreviewed", "split", role) == "rebuild_track"
    role["crop_exclusion"] = True
    assert route("auto_unreviewed", "split", role) == "exclude_crop"


def test_proxy_never_becomes_behavior():
    assert route("proxy", "no_dense_audit", None) == "discard_proxy_label"
    assert route("historical_unreviewed", "no_dense_audit", None) == "recover_original_evidence"


def test_distinct_people_and_overlapping_windows_count_frame_once():
    a = dict(track="1", source_sha256="x", frames=[1, 2], action="exclude_crop")
    rows = [a, dict(a, frames=[2, 3]), dict(a, track="2"), dict(a, source_sha256="y", track="3")]
    assert counts(rows)["unique_frames"] == 5


@pytest.mark.parametrize("change", [dict(track="3"), dict(source="other"), dict(window=5),
                                    dict(mask=[True]), dict(frame_ids=[2, 1]), dict(reason="competition")])
def test_mismatched_evidence_rejected(change):
    w = dict(id=1, track="2")
    verdict = dict(window=1, track="2", source="v", geometry="split")
    geom = dict(verdict, reason="split", mask=[True, False], frame_ids=[1, 2])
    check_join(w, "v", verdict, geom, [1, 2])
    with pytest.raises(ValueError):
        check_join(w, "v", verdict, dict(geom, **change), [1, 2])


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        unique([{"id": 1}, {"id": 1}], "id")
