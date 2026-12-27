from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_semantic_index import make_inputs
from v3_semantic_fit import align, paired


def crops():
    return [[np.full((2,2,3),i+j,dtype=np.uint8) for j in range(3)] for i in range(16)]


def test_aligned_counterfactual():
    frames=crops()
    frames[3]=None
    for j,(ordered,still) in enumerate(make_inputs(frames)):
        assert ordered[0,0,0,0]==j
        assert still[0,0,0,0]==15+j
        assert (ordered[3]==127).all() and (still[3]==127).all()
        assert np.array_equal(ordered[-1],still[-1])


@pytest.mark.parametrize('missing',[[15],list(range(5))])
def test_missing_support(missing):
    frames=crops()
    for i in missing:
        frames[i]=None
    with pytest.raises(ValueError):
        make_inputs(frames)


def test_struggling_endpoint_excluded():
    rows=[dict(endpoint=i,mask=torch.ones(16,dtype=torch.bool)) for i in range(3)]
    data=dict(ids=[0,2],x=torch.zeros(2,2,2048),masks=torch.ones(2,16,dtype=torch.bool))
    assert align(data,rows)=={0:0,2:1}
    for key,value in [('ids',[2,0]),('masks',~data['masks']),('x',data['x']+torch.nan)]:
        with pytest.raises(ValueError):
            align({**data,key:value},rows)


def test_pair_wins_and_losses():
    r=paired(torch.tensor([0,1,0,1]),torch.tensor([.51,.9,.49,.1]),torch.tensor([.1,.1,.9,.9]))
    assert r['corrected']==1 and r['lost']==1
    assert r['confusion']==[[1,1],[1,1]]


def test_incomplete_risk():
    with pytest.raises(ValueError):
        paired(torch.tensor([0,1]),torch.tensor([.1,.9]),torch.tensor([.7]))
