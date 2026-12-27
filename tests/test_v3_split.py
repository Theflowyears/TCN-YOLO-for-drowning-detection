"""Freeze checks use fake recordings and signed review fixture, not project approvals."""
import json
from pathlib import Path
import sqlite3
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import v3_split as split
from v3_registry import SCHEMA
from v3_review_import import accept


@pytest.fixture
def reviewed(tmp_path,monkeypatch):
    dbfile=tmp_path/'registry.sqlite'
    monkeypatch.setattr(split,'DB',dbfile)
    monkeypatch.setattr(split,'OUT',tmp_path)
    monkeypatch.setattr(split,'protected',lambda:(set(),set(),set()))
    raw=tmp_path/'raw'
    raw.write_bytes(b'video')
    h=split.sha(raw)
    proof=tmp_path/'license'
    proof.write_bytes(b'rights')
    db=sqlite3.connect(dbfile)
    db.row_factory=sqlite3.Row
    db.executescript(SCHEMA)
    db.execute("INSERT INTO Sessions VALUES ('group')")
    db.execute("INSERT INTO Sources VALUES(?,?,'test','test',30,12,'group')",(h,str(raw)))
    db.execute("INSERT INTO Tracks VALUES('1',?,'surface','auto','auto_drill_active','R01',0,12,'[]','pending_review')",(h,))
    for f in range(0,12,3):
        db.execute("INSERT INTO Frames VALUES('1',?,?,?,0,'quarantine')",(f,f/30,'[0,0,0.2,0.2]'))
    clip=dict(source_sha256=h,clip_sha256=h,file='raw',start=0,end=12)
    (tmp_path/'media.json').write_text(json.dumps({'1':clip}))
    segments=[dict(person='x',role='swimmer',state='normal',behavior='N01',start=0,stop=3,occluded=False),
              dict(person='x',role='unknown',state='unknown',behavior='unknown',start=3,stop=6,occluded=True),
              dict(person='x',role='victim',state='distress',behavior='P01',start=6,stop=10,occluded=False)]
    for reviewer in ['one','two']:
        accept(db,dict(segments=segments,track='1',reviewer=reviewer,revision=1,rights_evidence='license',
                       evidence='demo',source_sha256=h,clip_sha256=h,coexist=False,outcome='annotated'),tmp_path)
    db.commit()
    db.close()
    row=dict(source_sha256=h,group='group',session_id='session',split='train',license='test',
             license_ok=True,rights_evidence='license',rights_sha256=split.sha(proof),ssl_frames=[11])
    manifest=tmp_path/'manifest.json'
    manifest.write_text(json.dumps([row]))
    return manifest,tmp_path/'out.json',row


def test_signed_frames(reviewed):
    path,out,r=reviewed
    data=split.freeze(path,out)
    assert data['supervised_unique']==3 and data['ssl_allocated']==1
    result=split.load_approved(out)
    assert data['masked_slots']==1
    assert [v['label'] for v in result.values()]==[0,-100,1,1]
    assert [k[2] for k in result]==[0,3,6,9]
    with pytest.raises(FileExistsError):
        split.freeze(path,out)


@pytest.mark.parametrize('change',['manifest','registry','frozen','license','raw'])
def test_stale(reviewed,change):
    path,out,r=reviewed
    split.freeze(path,out)
    if change=='registry':
        with sqlite3.connect(split.DB) as db:
            db.execute("UPDATE Frames SET valid=1 WHERE frame=0")
    elif change=='frozen':
        data=split.read(out)
        data['approved'][0]['label']=1
        out.write_text(json.dumps(data))
    elif change=='manifest':
        path.write_text(json.dumps([r],indent=2))
    else:
        (path.parent/change).write_bytes(b'changed')
    with pytest.raises(ValueError):
        split.load_approved(out)


@pytest.mark.parametrize('column,value',[('license_ok',False),('license',' '),('ssl_frames',[0]),
                                         ('ssl_frames',[11,11]),('split','blind'),('group','alias')])
def test_block(reviewed,column,value):
    path,out,r=reviewed
    r[column]=value
    path.write_text(json.dumps([r]))
    with pytest.raises(ValueError):
        split.freeze(path,out)
    assert not out.exists()


def test_session_overlap(reviewed):
    path,out,r=reviewed
    path.write_text(json.dumps([r,dict(r,split='development',source_sha256='b'*64,group='different',ssl_frames=[])]))
    with pytest.raises(ValueError,match='partition conflict'):
        split.freeze(path,out)


@pytest.mark.parametrize('query',['DELETE FROM Reviews WHERE reviewer="one"',
                                   'UPDATE Events SET person="intruder"','DELETE FROM Events',
                                   'UPDATE Reviews SET digest="fake" WHERE reviewer="one"'])
def test_requires_evidence(reviewed,query):
    path,out,_=reviewed
    with sqlite3.connect(split.DB) as db:
        db.execute(query)
    with pytest.raises(ValueError):
        split.freeze(path,out)


def test_held_out_hash(reviewed,monkeypatch):
    path,out,r=reviewed
    monkeypatch.setattr(split,'protected',lambda:(set(),{r['source_sha256']},set()))
    with pytest.raises(ValueError,match='reserved'):
        split.freeze(path,out)


@pytest.mark.parametrize('person,start,index,expected',[
    ('x',6,1,True),('unknown',6,1,False),('y',6,1,False),('x',7,1,False)])
def test_mask_requires_continuity(person,start,index,expected):
    events=[dict(person='x',start=0,stop=3,state='normal',occluded=False),
            dict(person=person,start=3,stop=6,state='unknown',occluded=True),
            dict(person='x',start=start,stop=9,state='distress',occluded=False)]
    assert split.confirmed_gap(events,index)==expected
    assert not split.confirmed_gap(events[1:],0)
    assert not split.confirmed_gap(events[:2],1)


@pytest.mark.parametrize('partition',['development','blind'])
def test_exposed_pool_recording_cannot_be_held_out(reviewed,partition):
    path,out,row=reviewed
    other=dict(row,source_sha256='b'*64,session_id='other',group='other',ssl_frames=[],
               split=partition,parent_url='https://youtu.be/nANNAtq8Bpw?t=12')
    path.write_text(json.dumps([row,other]))
    with pytest.raises(ValueError,match='pool annotation exposure'):
        split.freeze(path,out)
    assert not out.exists()
