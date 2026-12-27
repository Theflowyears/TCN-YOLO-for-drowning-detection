import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import v3_pair_guard as guard


def inputs():
    rows=[dict(group='g'+str(i),source_sha256=str(i)*64,fold=i,split='train') for i in range(5)]
    folds={str(i):dict(heldout_groups=[r['group']],train_groups=['outside'],
                       train_sha256=['f'*64],detector_sha256='a'*64) for i,r in enumerate(rows)}
    return rows,folds


def test_external_detector_can_share_identical_history():
    rows,folds=inputs()
    assert guard.validate_folds(rows,folds)=={'g'+str(i):str(i) for i in range(5)}


@pytest.mark.parametrize('key',['session_id','actor_session','duplicate_cluster','parent_sha256'])
def test_connected_groups_cannot_span_folds(key):
    rows,folds=inputs()
    rows[0][key]=rows[1][key]='c'*64
    with pytest.raises(ValueError,match='multiple'):
        guard.validate_folds(rows,folds)


def test_fold_aliases_and_detector_lineage():
    rows,folds=inputs()
    rows[0]['group']='dvids:921312'
    folds['0']['heldout_groups']=['dvids:okinawa_watercraft_2024']
    guard.validate_folds(rows,folds)
    folds['1']['heldout_groups'].append('dvids:921312')
    with pytest.raises(ValueError,match='duplicate'):
        guard.validate_folds(rows,folds)
    rows,folds=inputs()
    folds['2']['train_groups']=['g3']
    with pytest.raises(ValueError,match='inconsistent'):
        guard.validate_folds(rows,folds)


def test_parent_in_training_even_with_case_change():
    rows,folds=inputs()
    rows[0]['parent_sha256']='F'*64
    with pytest.raises(ValueError,match='parent'):
        guard.validate_folds(rows,folds)


def test_accumulated_sample_drift(monkeypatch):
    monkeypatch.setattr(guard,'check_clock',lambda *args:dict(fps=23.976))
    guard.sample_clock('clip',[732,734,737,739,742])
    with pytest.raises(ValueError,match='drift'):
        guard.sample_clock('clip',[732,734,736,738,740])
