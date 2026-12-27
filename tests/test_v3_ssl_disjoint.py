from pathlib import Path
import sys
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_ssl_disjoint import folds,subset


def test_same_day_never_spans_outer_folds():
    dates={str(i):str(i//2+1) for i in range(16)}
    clips=list(dates)+['0']*12
    parts=folds(clips,dates)
    assert parts==folds(clips[::-1],dates)
    assert sorted(g for p in parts for g in p)==sorted(dates)
    assert all(any({str(i),str(i+1)}<=p for p in parts) for i in range(0,16,2))


def test_requires_independent_days():
    with pytest.raises(ValueError):
        folds(list('abcdef'),dict.fromkeys('abcdef','same'))


def test_train_and_probe_have_same_fit_records():
    clips=list('abcabdd')
    data=dict(clips=clips,features=torch.arange(7),frames=list(range(7)),sources=clips,track_ids=clips)
    train=subset(data,{'d'},{'a'})
    probe=subset(data,{'a'},{'d'})
    assert train['frames']==[0,1,2,3,4]
    assert probe['frames']==[1,2,4,5,6]
    assert train['features'].tolist()==train['frames']
    assert set(train['frames'])&set(probe['frames'])=={1,2,4}
    with pytest.raises(ValueError):
        subset(data,{'a'},{'a'})
