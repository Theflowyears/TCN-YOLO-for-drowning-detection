from pathlib import Path
import sys
import json
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_sources_dvids import media,CAT,segment
from v3_dvids_motion import window
from v3_ssl_expand import augment


def test_prior_video_ids_include_other_libraries(tmp_path):
    from v3_sources_dvids import previous_ids
    for p in ['dvids_water_rescue/11.mp4','rescue_v2_candidates/dvids/22.mp4','nested/33.assembled.mp4']:
        (tmp_path/p).parent.mkdir(parents=True,exist_ok=True)
        (tmp_path/p).touch()
    assert previous_ids(tmp_path)=={'11','22','33'}


def test_only_public_originals():
    rows=json.loads(CAT.read_text(encoding='utf-8-sig'))
    assert len({media(r) for r in rows})==len(rows)
    assert media(rows[0]).endswith('/2311/DOD_110012594/DOD_110012594.mp4')
    for invalid in [dict(rights=False),dict(filename='../test'),dict(url='https://unknown.example/video/5/a')]:
        with pytest.raises(ValueError):media({**rows[0],**invalid})


def test_extra_catalog_is_disjoint_and_traceable():
    from v3_extra_motion import CATALOG,read,location
    extra=read(CATALOG)
    rows=extra+read(CAT)
    assert len({media(r) for r in rows})==len(rows)
    assert len({r['url'].split('/')[4] for r in rows})==len(rows)
    assert all(r['taken'] and location(r) and r['virin'] and r['terms']=='https://www.dvidshub.net/about/copyright' for r in extra)


def test_extra_rejects_protected_and_changed_metadata():
    from v3_extra_motion import CATALOG,read,check,SOURCE,ROOT,canonical
    item=read(CATALOG)[0]
    uid=item['url'].split('/')[4]
    row=dict(**item,sha256='hash',status='pending_review',media=media(item),
             path=str((SOURCE/(uid+'.mp4')).relative_to(ROOT)))
    check(item,row,set(),set(),set())
    for sets in [({uid},set(),set()),(set(),{'hash'},set()),(set(),set(),{canonical('dvids:'+uid)})]:
        with pytest.raises(ValueError):check(item,row,*sets)
    for change in [dict(status='blind'),dict(virin='changed'),dict(path='other.mp4')]:
        with pytest.raises(ValueError):check(item,{**row,**change},set(),set(),set())


def test_extra_progress_excludes_partial_and_duplicate(tmp_path):
    from run_v3 import extra_progress
    items=[dict(url=f'https://www.dvidshub.net/video/{k}/clip') for k in range(3)]
    (tmp_path/'2.part').write_bytes(b'abc')
    for k in (0,1):
        (tmp_path/f'{k}.mp4').write_bytes(b'ab')
        (tmp_path/f'{k}.json').write_text(json.dumps(dict(**items[k],status='pending_review',
                frames=30,seconds=1,bytes=2,sha256='same')))
    report=extra_progress(tmp_path,items)
    assert report==dict(catalog=3,decoded_unique=1,partial_bytes=3,supervised=0,blind=0,bytes=2,frames=30,seconds=1)
    (tmp_path/'1.mp4').write_bytes(b'a')
    with pytest.raises(ValueError):extra_progress(tmp_path,items)


def test_reject_changed_remote(monkeypatch):
    class R:
        status_code=206
        headers={'Content-Range':'bytes 3-5/10','ETag':'new'}
        content=b'abc'
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def raise_for_status(self):pass
    monkeypatch.setattr('requests.get',lambda *a,**k:R())
    assert segment('test',3,5,10,'new')[0]==b'abc'
    with pytest.raises(ValueError):segment('test',3,5,10,'old')
    with pytest.raises(ValueError):segment('test',3,5,12,'new')
    with pytest.raises(ValueError):segment('test',4,6,10,'new')


def test_missing_time_cannot_be_motion():
    seq=[(i,None,None,i/10) for i in range(16)]
    assert window(seq[:-1]) is None
    seq[9]=(10,None,None,1.0)
    assert window(seq) is None


def test_frozen_fold_and_unique_frames():
    base=dict(clips=list('abcdefgh'),validation_groups=['h'],sources=list('ABCDEFGH'),
              frames=[list(range(16))]*8,track_ids=[1]*8,features=torch.zeros(8,16,32))
    w=dict(group='i',source='I',frames=list(range(16)),track=2,x=torch.ones(16,32))
    expanded=augment(base,[w,dict(w,frames=list(range(16,32)))])
    assert expanded['clips']==list('abcdefghi')
    assert torch.equal(expanded['features'][:8],base['features'])
    assert expanded['validation_groups']==['h']
    for bad in [dict(group='h'),dict(source='A'),dict(frames=[0]*16),dict(frames=list(reversed(range(16)))),
                dict(x=torch.full((16,32),float('nan'))),dict(x=torch.ones(16,30))]:
        with pytest.raises(ValueError):augment(base,[{**w,**bad}])

def test_expansion_route_keeps_default(monkeypatch):
    from types import SimpleNamespace
    import run_v3
    monkeypatch.setattr(run_v3,'call',lambda *args:args)
    a=SimpleNamespace(mode='pretrain',branch='surface',device='cpu',seed=123,out=None,expanded=True)
    assert run_v3.run(a)==('v3_ssl_expand','--seed',123)
    a.expanded=False
    assert run_v3.run(a)==('v3_ssl_folds','--seed',123)

def test_water_screen_requires_same_context_at_all_three_times():
    import numpy as np
    from v3_water_context import screen
    scores=np.zeros((3,8))
    scores[:,1]=.1
    assert screen(scores)=='consistent_water'
    scores[2,5]=.15
    assert screen(scores)=='uncertain'
    scores[:,5]=.15
    assert screen(scores)=='likely_other'
    with pytest.raises(ValueError):screen(scores[:2])
    scores[0,0]=np.nan
    with pytest.raises(ValueError):screen(scores)

def test_context_filter_never_refills_or_changes_baseline():
    from v3_ssl_water import filtered
    pack=dict(features=torch.arange(11),sources=list(range(11)),frames=[[j] for j in range(11)],
              track_ids=['a']*11,clips=list('abcdefgh')+['dvids:11','dvids:22','dvids:33'],
              validation_groups=['h'])
    votes={('11','a',8):'uncertain',('22','a',9):'consistent_water',('33','a',10):'likely_other'}
    out=filtered(pack,8,votes)
    assert out['features'].tolist()==[*range(8),9]
    assert out['clips']==list('abcdefgh')+['dvids:22']
    assert len(pack['clips'])==11
    with pytest.raises(ValueError,match='validation'):
        filtered(dict(pack,validation_groups=['dvids:11']),8,votes)


def test_incremental_water_batch_keeps_three_views_per_track(monkeypatch):
    import numpy as np
    import v3_extra_water as e
    ws=[dict(frames=list(range(i*16,i*16+16)),track=i) for i in range(4)]
    monkeypatch.setattr(e.water,'crops',lambda *a:iter(range(12)))
    batches=[]
    def predict(batch):
        batches.append(batch)
        scores=np.zeros((len(batch),8))
        scores[:,0]=.2
        return scores
    rows=e.predict(None,ws,predict)
    assert batches==[list(range(9)),[9,10,11]]
    e.validate(rows,ws)
    assert all(r['context']=='consistent_water' for r in rows)
    with pytest.raises(ValueError):e.validate(rows[:-1],ws)
    with pytest.raises(ValueError):e.validate(rows[::-1],ws)
    with pytest.raises(ValueError):e.validate([dict(rows[0],context='uncertain'),*rows[1:]],ws)
    ws[1]['frames'][2]=1
    with pytest.raises(ValueError):e.validate(rows,ws)


def test_incremental_water_rejects_incomplete_decode(monkeypatch):
    import v3_extra_water as e
    monkeypatch.setattr(e.water,'crops',lambda *a:iter([1,2]))
    with pytest.raises(ValueError,match='incomplete image'):e.predict(None,[{}],None)


def test_drownai_duplicate_thumbnail_is_not_unique():
    import numpy as np
    from v3_drownai_audit import compare
    x=np.zeros((48,64,3),dtype=np.uint8)
    y=np.full_like(x,255)
    assert compare(np.stack([x,y,y]),y)==dict(nearest=1,mae=0,runner_up=0,identical_thumbnails=2)
    assert compare(np.stack([x,x]),y)['mae']==255
