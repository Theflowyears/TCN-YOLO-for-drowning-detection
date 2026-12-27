from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_overlap_folds import intervals
from v3_ssl_screened import screened_subset


def test_overlap_includes_disconnected_hits_and_guard():
    records={'a':{0:5,1:7,2:4,10:6},'b':{5:5,6:7,7:4,15:6}}
    match=dict(uid='a',other='b',start=0,other_start=5,matching_seconds=4)
    flags=intervals(records,[match])
    assert flags['a']=={-1,0,1,2,3,9,10,11}
    assert flags['b']=={4,5,6,7,8,14,15,16}
    with pytest.raises(ValueError,match='stale'):
        intervals(records,[dict(match,matching_seconds=3)])


def test_screened_folds_keep_validation_aligned_and_drop_unscanned():
    names=[str(i) for i in range(11)]
    pack=dict(clips=names,sources=names,frames=[[i] for i in range(11)],
              track_ids=names,features=torch.arange(11),validation_groups=['8','9'])
    allowed=set(names[:9])
    data=screened_subset(pack,allowed)
    assert data['validation_groups']==['8']
    assert data['source_groups']==names[:9]
    assert data['track_ids']==data['clips']==data['sources']==names[:9]
    assert data['features'].tolist()==[r[0] for r in data['frames']]==list(range(9))
    with pytest.raises(ValueError,match='empty screened'):
        screened_subset(pack,allowed-{'8'})


def test_ssl_holdout_and_indirect_overlap_are_exposed(tmp_path):
    import json
    from v3_split import ssl_exposure
    folder=tmp_path/'pretraining/E23f/42'
    folder.mkdir(parents=True)
    torch.save(dict(features=torch.ones(2,16,32),sources=['a','b'],clips=['dvids:1','dvids:2'],
                    validation_groups=['dvids:2']),folder/'fold0.pt')
    overlap=tmp_path/'acquisition/dvids_overlap'
    overlap.mkdir(parents=True)
    refs={str(i):dict(sha256=h,group='dvids:'+str(i)) for i,h in enumerate('abcde',1)}
    links=[dict(uid='3',other='4'),dict(uid='2',other='3')]
    (overlap/'report.json').write_text(json.dumps(dict(rows=refs,matches=links)))
    hashes,groups=ssl_exposure(tmp_path)
    assert hashes==set('abcd')
    assert groups=={'dvids:1','dvids:2','dvids:3','dvids:4'}


def test_screened_cache_preserves_original_frame_indices():
    from v3_screened_transfer import compare
    p=dict(features=torch.ones(1,16,32),frames=[list(range(16))],clips=['g'],track_ids=[3],
           sources=['x'],validation_groups=[],source_groups=['g'])
    compare(p,dict(p))
    with pytest.raises(ValueError,match='split'):
        compare(p,dict(p,frames=[list(range(1,17))]))
    with pytest.raises(ValueError,match='inputs'):
        compare(p,dict(p,features=torch.zeros_like(p['features'])))


def test_screened_bundle_rejects_changed_encoder(tmp_path):
    import json
    from run_v3 import screened_files,sha
    def save(rel,data):
        path=tmp_path/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data))
        return path
    trials=[]
    transfer=[]
    for seed in (42,123,2026):
        folds=[{} for _ in range(5)]
        for arm in ('E23f','E23g'):
            inputs=[]
            for i,fold in enumerate(folds):
                enc=save(f'pretraining/{arm}/{seed}/fold{i}.pth',[arm,seed,i])
                model=save(f'motion/UDDD_index/screened/{seed}_{arm}_{i}.pt',[arm,seed,i,'model'])
                fold[arm]=dict(fold=i,checksum=sha(enc))
                inputs.append(dict(fold=i,checksum=sha(model),initial=sha(enc)))
            transfer.append(dict(seed=seed,arm=arm,folds=inputs))
        trials.append(dict(seed=seed,folds=folds))
    src=save('pretraining/E23g/summary.json',dict(trials=trials))
    save('pretraining/E23g/audit.json',dict(source=sha(src),verified=30))
    save('motion/UDDD_index/screened/report.json',dict(parent=sha(src),diagnostic_only=True,trials=transfer))
    assert len(set(screened_files(tmp_path)))==62
    enc.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed screened'):
        list(screened_files(tmp_path))
