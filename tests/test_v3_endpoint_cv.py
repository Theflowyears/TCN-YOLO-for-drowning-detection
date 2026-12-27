import pytest
import torch
from drone_rescue.data.build import concat_payloads, subset_payload
from drone_rescue.training import train


def pack():
    return dict(label_mode='endpoint_v3', feature_profile='motion', window=6,
                features=torch.randn(12,32), mask=torch.tensor([[1,0,1,1,1,1]]*2).bool(),
                frame_y=torch.tensor([1,-100,0,1,-100,0,0,-100,1,0,-100,1]),
                labels=torch.tensor([0,1]), lengths=torch.tensor([6,6]), groups=['a','b'],
                track_ids=[4,5], splits=['train','val'], views=['surface','aerial'],
                source_sha256=['file1','file2'], frame_ids=[list(range(6)), list(range(10,16))],
                sample_kind=['prediction','manual'])


def test_v3_preserve_window_identity():
    p=pack()
    merged=concat_payloads([subset_payload(p, {s}) for s in ('val','train')])
    assert merged['frame_ids'][0][0]==10
    for key in ('source_sha256','views','sample_kind','track_ids'):
        assert merged[key]==p[key][::-1]
    assert train._dense_payload(merged)[3].tolist()==[1,0]
    with pytest.raises(ValueError,match='train-only'):
        train._training_payload(merged)
    with pytest.raises(ValueError,match='cannot mix'):
        concat_payloads([p,dict(p,label_mode=None)])
    with pytest.raises(ValueError,match='lineage'):
        concat_payloads([dict(p,source_sha256=[])])


@pytest.mark.parametrize('key', ['frame_y','mask','groups','features','labels'])
def test_v3_reject_corrupt_window(key):
    p=pack()
    if key=='groups':
        del p[key]
    else:
        p[key]=p[key].float()
        p[key].flatten()[0]=float('nan') if key=='features' else .75
    with pytest.raises(ValueError):
        train._dense_payload(p)


def test_v3_prefix_keeps_unknown_observations_and_holes():
    torch.manual_seed(42)
    _,mask,y,labels,*_=train._dense_payload(pack())
    m,l=train._endpoint_prefix(mask.repeat(64,1),y.repeat(64,1),1)
    assert not m[:,1].any() and m[:,3].all()
    assert torch.equal(m[:,4],m[:,5])
    assert 0 < m[:,5].sum() < len(m)
    assert torch.equal(l,torch.where(m[:,5], labels.repeat(64),1-labels.repeat(64)))
    m,l=train._endpoint_prefix(mask,y,12)
    assert torch.equal(m,mask) and torch.equal(l,labels)


def test_v3_fit_ignores_unknown_frame_loss(monkeypatch):
    x,m,y,l,*_=train._dense_payload(pack())
    called=[]
    def inspect(win,frame,mask,labels,targets,**kw):
        assert not mask[:,[1,4]].any()
        assert torch.equal(mask,targets!=-100)
        called.append(True)
        return loss(win,frame,mask,labels,targets,**kw)
    loss=train.masked_multi_task_loss
    monkeypatch.setattr(train,'masked_multi_task_loss',inspect)
    train._train_fold(x,m,y,l,torch.arange(2),torch.empty(0,dtype=torch.long),
                      train.TrainConfig(epochs=1),32,42,endpoint=True)
    assert called
