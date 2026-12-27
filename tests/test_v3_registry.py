import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import v3_registry as reg
from v3_review_import import validate


@pytest.fixture
def sample(tmp_path):
    p=tmp_path/'video'
    p.write_bytes(b'sample')
    h=reg.sha(p)
    db=sqlite3.connect(':memory:')
    db.row_factory=sqlite3.Row
    db.executescript(reg.SCHEMA)
    db.execute("INSERT INTO Sessions VALUES('g')")
    db.execute("INSERT INTO Sources VALUES(?,?,'website','research',25,120,'g')",(h,str(p)))
    db.execute("INSERT INTO Tracks VALUES('7',?,'surface','auto','auto_drill_active','R01',30,75,'[]','pending_review')",(h,))
    (tmp_path/'media.json').write_text(json.dumps({'7':dict(start=0,end=120,source_sha256=h,clip_sha256=h,file='video')}))
    row=dict(track='7',source_sha256=h,clip_sha256=h,outcome='annotated',reviewer='A',revision=1,
             segments=[dict(start=20,stop=55,person='3',role='victim',behavior='P04',state='distress',occluded=False)],
             evidence='publisher role and timing',rights_evidence='license text',coexist=True)
    yield db,row,tmp_path
    db.close()


def test_trace_concurrent_people():
    from v3_review_trace import cross_checks
    a=[0.,0.,.25,.25]
    b=[.7,.7,.9,.9]
    observed={('a',0):[('1',a),('2',b)],('a',3):[('2',a),('1',a)],('b',3):[('1',a)]}
    pair,=cross_checks(observed,{'1':1,'2':0})
    assert pair['common_samples']==2 and pair['overlap_frames']==[3]
    assert pair['different_proposed_labels'] and pair['peak_iou']==1


def test_two_distinct_reviews(sample):
    db,r,p=sample
    assert reg.accept(db,r,p)=='pending_review'
    assert reg.accept(db,dict(r,reviewer='B'),p)=='human_verified'
    assert db.execute('SELECT count(*) FROM Events').fetchone()[0]==1
    assert reg.summary(db)['approved_for_quota']==0


def test_notes_dont_change_votes(sample):
    db,r,p=sample
    reg.accept(db,r,p)
    assert reg.accept(db,dict(r,reviewer='b',evidence='confirmed independently'),p)=='human_verified'


def test_conflict(sample):
    db,r,p=sample
    reg.accept(db,r,p)
    assert reg.accept(db,dict(r,reviewer='b',segments=[dict(r['segments'][0],person='x')]),p)=='pending_review'
    assert reg.accept(db,dict(r,reviewer='c'),p)=='pending_review'


def test_revisions(sample):
    db,r,p=sample
    reg.accept(db,r,p)
    reg.accept(db,dict(r,reviewer='b'),p)
    with pytest.raises(ValueError):
        reg.accept(db,dict(r,revision=2),p)
    assert reg.accept(db,dict(r,revision=2,revision_reason='incorrect start'),p)=='pending_review'
    assert not db.execute('SELECT * FROM CurrentEvents').fetchall()
    with pytest.raises(ValueError):
        reg.accept(db,dict(r,reviewer='c'),p)
    assert db.execute('SELECT count(*) FROM Reviews').fetchone()[0]==3


@pytest.mark.parametrize('reviewer',['a','  A','A'])
def test_duplicate(sample,reviewer):
    db,r,p=sample
    reg.accept(db,r,p)
    with pytest.raises(sqlite3.IntegrityError):
        reg.accept(db,dict(r,reviewer=reviewer),p)


@pytest.mark.parametrize('change',[dict(evidence=''),dict(reviewer='  '),dict(rights_evidence=''),
    dict(revision=0),dict(revision=3),dict(revision=True),dict(coexist=1),dict(outcome='publisher_verified'),
    dict(segments=[]),dict(source_sha256='x'),dict(clip_sha256='x'),dict(outcome='rejected')])
def test_invalid_record(sample,change):
    db,r,p=sample
    with pytest.raises(ValueError):
        reg.accept(db,dict(r,**change),p)
    assert not db.execute('SELECT * FROM Reviews').fetchall()


@pytest.mark.parametrize('change',[dict(person=' '),dict(behavior='P11'),dict(behavior='N13'),dict(role='swimmer'),
    dict(start=-1),dict(stop=121),dict(start=55),dict(start=2.5),dict(state='auto'),dict(occluded=True)])
def test_invalid_segment(sample,change):
    db,r,p=sample
    with pytest.raises(ValueError):
        validate(dict(r['segments'][0],**change),0,120)


def test_overlap(sample):
    db,r,p=sample
    r['segments']*=2
    with pytest.raises(ValueError):
        reg.accept(db,r,p)


def test_source_changed(sample):
    db,r,p=sample
    (p/'video').write_bytes(b'changed')
    with pytest.raises(ValueError):
        reg.accept(db,r,p)


def test_mask_unknown(sample):
    db,r,p=sample
    r['segments']=[dict(start=20,stop=55,person='x',role='unknown',behavior='unknown',state='unknown',occluded=True)]
    reg.accept(db,r,p)
    assert reg.accept(db,dict(r,reviewer='B'),p)=='pending_review'


@pytest.mark.parametrize('state',['rejected','ssl_only','pending_review'])
def test_non_supervised(sample,state):
    db,r,p=sample
    assert reg.accept(db,dict(r,outcome=state,segments=[]),p)=='pending_review'
    assert reg.accept(db,dict(r,outcome=state,segments=[],reviewer='B'),p)==state
    assert not db.execute('SELECT * FROM Events').fetchall()

