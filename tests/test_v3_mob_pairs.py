from pathlib import Path
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_mob_pairs import usable,window,totals


@pytest.mark.parametrize('ids,reason',[
    ([None]*6,'missed'),
    (['a',None,None,None,'a','a'],'paired'),
    (['a',None,None,None,None,'a'],'interrupted'),
    (['a','a','b','b',None,'b'],'split'),
    ([None,None,None,None,'a','a'],'short'),
    (['a','a','a',None,None,None],'missing_endpoint')])
def test_segment_integrity(ids,reason):
    assert usable(ids,[i/10 for i in range(len(ids))])==reason


def example(missing=()):
    frames=list(range(0,48,3))
    b=(.2,.25,.45,.70)
    im=np.random.default_rng(42).integers(0,255,(128,128,3),dtype=np.uint8)
    rows={f:(128,128,{4:b}) for f in frames}
    w=dict(track=4,frames=frames,boxes=[b]*16)
    batch=[(f,f/30,im,dict(time=f/30,frame=f,detections=[] if f in missing else
            [dict(box=b,confidence=.99)])) for f in frames]
    return window(w,rows,batch,30)


def test_missing_person_windows_are_counted():
    w=example(range(48))
    result=totals([w])
    assert result['detector_missed_windows']==1
    for k in ('K0','K5'):
        assert result[k]['truth']==16 and result[k]['hits']==0
        assert result[k]['reasons']=={'missed':1}
        assert 'x' not in w[k]


def test_gaps_preserved_in_both_paired_streams():
    w=example({9,12})
    for k in ('K0','K5'):
        r=w[k]
        assert r['reason']=='paired'
        assert r['mask'].tolist()==[True]*3+[False]*2+[True]*11
        assert torch.count_nonzero(r['x'][3:5])==0
        assert r['x'][5,31]==9
        assert r['boxes'][3:5]==[None,None]
    assert totals([w])['K5']['paired_observations']==14


def test_identical_boxes_have_identical_motion():
    w=example()
    for k in ('K0','K5'):
        torch.testing.assert_close(w['manual'],w[k]['x'],rtol=0,atol=0)
