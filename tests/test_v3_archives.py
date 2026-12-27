import hashlib
import json
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_kaggle_audit import audit


def test_public_archive_quarantine(tmp_path):
    p=tmp_path/'v1.zip'
    with zipfile.ZipFile(p,'w') as z:
        z.writestr('data.yaml','names: [swimming, drowning]')
        for i in range(2):
            z.writestr(f'images/train/frame.rf.{i}.jpg',bytes([i]))
            z.writestr(f'labels/train/frame.rf.{i}.txt',f'{i} 0.5 0.5 0.1 0.2')
        z.writestr('images/val/unseen.jpg',b'protected')
        z.writestr('images/test/unseen.jpg',b'protected')
        z.writestr('best.pt',b'never load')
    p.with_suffix('.json').write_text(json.dumps(dict(ref='demo',license_hint='unknown',
        sha256=hashlib.sha256(p.read_bytes()).hexdigest())))
    result=audit(p,{hashlib.sha256(bytes([1])).hexdigest()})
    assert result['counts']=={'swimming':1,'drowning':1,'held_out_skipped':2}
    assert result['name_groups']==1 and result['training_images']==2
    assert result['exact_previous']==1 and not result['supervised'] and not result['blind']
    with p.open('ab') as f:f.write(b'corrupt')
    with pytest.raises(ValueError,match='archive changed'):
        audit(p,set())

def test_continuity_requires_adjacent_unambiguous_boxes():
    from v3_pool_teacher import continuity
    a,b=[0,0,.2,.2],[.7,.7,.9,.9]
    assert continuity([(i,[a,b] if i%2 else [b,a]) for i in range(16)])['best_run']==16
    assert continuity([(i,[a if i%2 else b]) for i in range(16)])['best_run']==1
    assert continuity([(0,[a]),(2,[a]),(3,[a,a])])['matched']==0


def test_pool_requires_matching_person_evidence():
    from v3_pool_check import compare
    obs=[dict(track='a',frame=i,source_sha256='src',sha256=str(i),competing=1) for i in range(3)]
    row=dict(track='a',source_sha256='src',view='surface',observations=obs,state='weak_positive')
    def scores():
        return {('a',i):dict(o,probabilities=[.9]*5) for i,o in enumerate(obs)}
    assert compare(row,scores())['agreement']
    assert not compare(dict(row,state='identity_conflict'),scores())['agreement']
    wrong=scores()
    wrong['a',0]['sha256']='other'
    with pytest.raises(ValueError,match='different crop'):
        compare(row,wrong)
    uncertain=scores()
    uncertain['a',1]['probabilities'][2]=.2
    assert not compare(row,uncertain)['agreement']


def test_cached_public_archive_rejects_changed_bytes(tmp_path,monkeypatch):
    import v3_kaggle as k
    ref=next(iter(k.DATA))
    monkeypatch.setattr(k,'OUT',tmp_path)
    class Meta:
        def raise_for_status(self):pass
        def json(self):return dict(ref=ref,currentVersionNumber=1,isPrivate=False,licenseName=k.DATA[ref])
    monkeypatch.setattr(k.requests,'get',lambda *a,**kw: Meta())
    path=tmp_path/ref.replace('/','_')/'v1.zip'
    path.parent.mkdir()
    path.write_bytes(b'altered')
    path.with_suffix('.json').write_text(json.dumps(dict(ref=ref,version=1,sha256='old')))
    with pytest.raises(ValueError,match='cached archive mismatch'):
        k.fetch(ref)

def test_rescuer_and_signal_id_conflict_is_quarantined(tmp_path):
    p=tmp_path/'v1.zip'
    with zipfile.ZipFile(p,'w') as z:
        z.writestr('data.yaml','names: [drowning_victim, responder_rescuer, swimmer_normal, waving_for_help]')
        z.writestr('train/images/a.jpg',b'image')
        z.writestr('train/labels/a.txt','1 .5 .5 .1 .1\n3 .5 .5 .2 .2')
    p.with_suffix('.json').write_text(json.dumps(dict(ref='usman34/hydrovigilance-uav-flood-vision-dataset',
        license_hint='MIT',sha256=hashlib.sha256(p.read_bytes()).hexdigest())))
    result=audit(p,set())
    assert set(result['class_conflicts'])=={1,3}
    assert result['counts']=={'unresolved_id_1':1,'unresolved_id_3':1}
