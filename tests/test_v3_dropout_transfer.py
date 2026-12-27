from pathlib import Path
import random
import sys
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_dropout_transfer import corrupt, templates


def pattern(*holes):
    return tuple(i not in holes for i in range(16))


def test_templates_disjoint_by_recording_and_pattern():
    def window(clip,mask):
        return dict(clip=f'DJI_0915_{clip:04}_40m',K5=dict(reason='paired',mask=torch.tensor(mask)))
    rows=[window(2,pattern(1)),window(3,pattern(2)),window(2,pattern(3)),window(3,pattern(3))]
    assert templates(rows)==[[pattern(1)],[pattern(2)]]


def test_holes_never_create_fake_observations():
    seq=list(range(16))
    seq[2]=None
    altered=corrupt(seq,[pattern(1,5)],random.Random(42))
    assert [i for i,x in enumerate(altered) if x is None]==[1,2,5]
    assert altered[-1]==15 and seq[1]==1


@pytest.mark.parametrize('mask',[pattern(),pattern(15),pattern(2,3,4,5),pattern(*range(14))])
def test_invalid_gap_or_missing_endpoint(mask):
    with pytest.raises(ValueError):
        corrupt(list(range(16)),[mask],random.Random(42))
