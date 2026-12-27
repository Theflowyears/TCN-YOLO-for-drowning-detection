import copy
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import v3_pair as old
import v3_pair_stream as stream
from v3_pair_pixels import differences, sequential


def fixture(tmp_path):
    rows=[]
    approved={}
    weight=tmp_path/'weights'
    weight.write_bytes(b'fixture')
    folds={str(i):dict(train_groups=['unrelated'],train_sha256=['f'*64],
                       heldout_groups=[f'g{i}',f'g{i+5}'],
                       weights=str(weight),detector_sha256=old.sha(weight)) for i in range(5)}
    for i in range(10):
        path=tmp_path/f'{i}.avi'
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),20,(96,64))
        assert writer.isOpened()
        for f in range(33):
            image=np.full((64,96,3),15*i,np.uint8)
            image[12:36,10+f:22+f]=255
            writer.write(image)
        writer.release()
        h=old.sha(path)
        obs=[]
        for j in range(16):
            f=2*j+2
            box=[(10+f)/96,12/64,(22+f)/96,36/64]
            approved[h,'1',f]=dict(group=f'g{i}',person=1,view='surface',box=box,
                                    label=-100 if j==3 else int(j>=8 and i%2))
            obs.append(dict(frame=f,person=1,gt=box,
                            detections=[] if j==6 else [dict(box=box,track_id=4)]))
        rows.append(dict(group=f'g{i}',view='surface',source_sha256=h,path=str(path),
                         split='train',fold=i%5,detector_sha256=old.sha(weight),
                         track_id=1,observations=obs))
    return rows,folds,approved


def test_sequential_features_equal_legacy_on_clean_video(tmp_path,monkeypatch):
    rows,folds,approved=fixture(tmp_path)
    monkeypatch.setattr(old,'load_blocked_groups',lambda:[])
    prior=old.assemble(copy.deepcopy(rows),folds,approved)
    new=stream.assemble(rows,folds,approved)
    for key in prior:
        if isinstance(prior[key],torch.Tensor):
            assert torch.equal(new[key],prior[key]),key
        elif key!='coverage':
            assert prior[key]==new[key],key
    assert new['coverage']['decoded_unique_slots']==160
    assert new['coverage']['missing_or_ambiguous']==10
    assert len(new['pair_preflight']['clocks'])==10
    assert new['sample_kind'].count('prediction')==10
    assert new['sample_kind'].count('perturbation')==5
    assert all(new['frame_y'].reshape(-1,16)[:,3]==-100)
    torch.save(new,tmp_path/'pack.pt')
    torch.load(tmp_path/'pack.pt',weights_only=True)


class Capture:
    def __init__(self,bad=False):
        self.n=0
        self.bad=bad
        self.retrieved=[]
        self.closed=False

    def get(self,k):
        if k==cv2.CAP_PROP_FPS:
            return 20
        if k==cv2.CAP_PROP_POS_FRAMES:
            return self.n
        assert k==cv2.CAP_PROP_POS_MSEC
        return 50*(self.n-1)+(12 if self.bad and self.n==6 else 0)

    def grab(self):
        self.n+=1
        return self.n<=33

    def retrieve(self):
        self.retrieved.append(self.n-1)
        return True,np.zeros((64,96,3),np.uint8)

    def release(self):
        self.closed=True


@pytest.mark.parametrize('bad',[False,True])
def test_shared_frames_and_intermediate_clock(tmp_path,monkeypatch,bad):
    rows,_,approved=fixture(tmp_path)
    t=rows[0]
    t['canonical_group']=t['group']
    other=copy.deepcopy(t)
    other['track_id']=2
    for q in other['observations']:
        q.update(person=2,gt=[.8,.1,.95,.4])
        approved[t['source_sha256'],'2',q['frame']]=dict(group='g0',person=2,view='surface',box=q['gt'],label=0)
    cap=Capture(bad)
    monkeypatch.setattr(cv2,'VideoCapture',lambda _:cap)
    args=(Path(t['path']),[t,other],approved,stream.random.Random(42),stream.Counter(),[],16)
    if bad:
        with pytest.raises(ValueError,match='inconsistent with inference'):
            stream.decode(*args)
    else:
        stream.decode(*args)
    assert cap.closed and cap.retrieved==list(range(2,33,2))


def test_pixel_audit_handles_timestamp_or_pixel_difference():
    row=dict(sha256='h',pts_ms=1.,shape=[16,16,3])
    frames={i:dict(row,seek=dict(row)) for i in range(4)}
    frames[1]['seek']['pts_ms']=2.
    frames[2]['seek']['sha256']='other'
    frames[3]=dict(row,seek_error='decode')
    assert differences(frames)==[1,2,3]
    with pytest.raises(ValueError,match='short decode'):
        list(sequential(Capture(),{33}))


def test_reallocate_jitter_without_excluding_difficult_pairs():
    items=[(dict(canonical_group=str(i)),[i],[('a',),('b',)]+([('c',)] if i%2==0 else []))
           for i in range(10)]
    selected=stream.select(items,stream.Counter())
    assert stream.Counter(x[2] for x in selected)=={0:10,1:10,2:5}
    assert {x[1][0] for x in selected if x[2]==1}==set(range(10))
    assert all(x[1][0]%2==0 for x in selected if x[2]==2)
    items[0][2].pop()
    with pytest.raises(ValueError,match='perturbations'):
        stream.select(items,stream.Counter())


def test_jitter_reassignment_obeys_source_cap():
    items=[(dict(canonical_group=str(i if i not in (3,5) else 1)),[i],[(),(),()])
           for i in range(20)]
    selected=stream.select(items,stream.Counter())
    groups=stream.Counter(x[0]['canonical_group'] for x in selected)
    assert groups['1']==7 and max(groups.values())<=.15*len(selected)
    items[7][0]['canonical_group']='1'
    with pytest.raises(ValueError,match='source cap'):
        stream.select(items,stream.Counter())


def test_pixel_report_does_not_accept_missing_probe(tmp_path,monkeypatch):
    import json
    import v3_pair_evidence as audit
    monkeypatch.setattr(audit,'ROOT',tmp_path)
    monkeypatch.setattr(audit,'REG',tmp_path)
    monkeypatch.setattr(audit,'inputs',lambda:[(None,'sample',{2,5},{2,5})])
    registry=tmp_path/'registry.sqlite'
    registry.write_bytes(b'example')
    folder=tmp_path/'reports/pair_pixels'
    folder.mkdir(parents=True)
    meta=dict(diagnostic_only=True,registry_sha256=audit.digest(registry))
    (folder.parent/'pair_clocks.json').write_text(json.dumps(dict(meta,
        guard_sha256=audit.digest(Path('scripts/v3_pair_guard.py')))))
    key=dict(source='sample',code=audit.digest(Path('scripts/v3_pair_pixels.py')),
             slots=[2,5],probes=[2,5])
    source=folder/'sample.json'
    source.write_text(json.dumps(dict(key=key,frames={'2':dict(seek_error='decode'),'5':{}},warnings=[])))
    record=dict(source='sample',report_sha256=audit.digest(source),unique_frames=2,probes=2,
                differences=[2],warnings=[])
    (folder/'summary.json').write_text(json.dumps(dict(meta,records=[record])))
    with pytest.raises(ValueError,match='inconsistent pixel audit'):
        audit.evidence()
