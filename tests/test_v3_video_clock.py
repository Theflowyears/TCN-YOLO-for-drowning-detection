from collections import deque
import pytest
from drone_rescue.inference.joint import clocked_clip


def test_clocked_rgb_padding_is_never_evidence():
    buf=deque(maxlen=16)
    frames,mask=clocked_clip(buf,40,'first')
    assert frames==['first']*16 and mask==[False]*15+[True]
    frames,mask=clocked_clip(buf,43,'second')
    assert frames[-4:]==['first','first','first','second']
    assert mask[-4:]==[True,False,False,True]
    assert len(buf)==sum(mask)==2
    with pytest.raises(ValueError):clocked_clip(buf,43,'stale')


def test_sparse_history_cannot_pass_eight_observations():
    buf=deque(maxlen=16)
    for i in range(0,49,3):
        frames,mask=clocked_clip(buf,i,i)
    assert len(buf)==sum(mask)==6
    assert min(frames)==33
    assert frames[-1]==48
    frames,mask=clocked_clip(buf,64,64)
    assert sum(mask)==1 and frames==[64]*16


def test_contiguous_frames_match_legacy_clips():
    buf=deque(maxlen=16)
    for i in range(40):
        frames,mask=clocked_clip(buf,i,i)
        assert frames==[max(0,t) for t in range(i-15,i+1)]
        assert mask==[t>=0 for t in range(i-15,i+1)]


def test_only_valid_masks_reach_replay():
    from pathlib import Path
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from v3_decisions import video_masks,combine,DualPolicy
    mask=[False]*9+[True]*7
    r=dict(track='b',frame=6,time=.6,confidence=.99,verified=True,reason='supported',
           box=[.1,.2,.3,.4],risk=.98,action=.98,valid_steps=7,video_mask=mask)
    clip=dict(fps=10,video_sha256='x',frame_count=10,start_frame=0,end_frame=10,evidence=[r])
    obs=combine(None,clip,DualPolicy())['graded']['observations'][0]
    assert obs['video_steps']==7 and not obs['valid_semantic'] and obs['video_mask']==mask
    for bad in [dict(valid_steps=8),dict(video_mask=mask[::-1]),dict(video_mask=[1]*16),
                dict(video_mask=[True]*7)]:
        with pytest.raises(ValueError):video_masks([{**r,**bad}])
    assert video_masks([{}])=={}
