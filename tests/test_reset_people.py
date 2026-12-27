from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reset_people import cached, result, save


def sample():
    det={'0':[[.1,.1,.5,.5]], '3':[]}
    return dict(result(det,det,{0,3},'src',['teacher','motion']),key='v1')


def test_saved_verified(tmp_path):
    dest=tmp_path/'clip.json'
    save(dest,sample())
    assert cached(dest,{0,3},'src',['teacher','motion'],'v1')
    assert not cached(dest,{0,3},'new',['teacher','motion'],'v1')
    assert not cached(dest,{0,3},'src',['teacher','other'],'v1')
    assert not cached(dest,{0,3},'src',['teacher','motion'],'v2')
    assert not cached(dest,{0},'src',['teacher','motion'],'v1')


@pytest.mark.parametrize('kind',['truncated','role','approved','extra_pair','missing','nan','negative','legacy'])
def test_rejects_corrupt_result(tmp_path,kind):
    dest=tmp_path/'clip.json'
    x=sample()
    if kind=='truncated':
        dest.write_text('{')
    else:
        if kind=='role':x['stats']['role']='rescue'
        if kind=='approved':x['stats']['approved']=1
        if kind=='extra_pair':x['pairs']['3']=[[0,0]]
        if kind=='missing':del x['teacher']['3']
        if kind=='legacy':del x['key']
        if kind=='negative':x['teacher']['0'][0][0]=-.2
        if kind=='nan':
            import json
            x['teacher']['0'][0][0]=float('nan')
            dest.write_text(json.dumps(x))
        else:
            save(dest,x)
    assert not cached(dest,{0,3},'src',['teacher','motion'],'v1')


def test_never_synthesizes_role_or_approval():
    stats=sample()['stats']
    assert stats['unambiguous_pair_frames']==1
    assert stats['approved']==0 and stats['role'] is None
    with pytest.raises(ValueError):
        result({}, {}, set(), 'source', [])


def test_missing_media_and_forged_sidecar(tmp_path):
    import json
    from reset_people import inventory
    folder=tmp_path/'reset_demo'
    folder.mkdir()
    p=folder/'1.mp4'
    row=dict(path='reset_demo/1.mp4',status='pending_review')
    (folder/'manifest.json').write_text(json.dumps([row]))
    with pytest.raises(ValueError):
        inventory(tmp_path,tmp_path)
    p.touch()
    p.with_suffix('.json').write_text('{}')
    with pytest.raises(ValueError):
        inventory(tmp_path,tmp_path)
    p.with_suffix('.json').write_text(json.dumps(row))
    assert inventory(tmp_path,tmp_path)==[(p,row)]
    (folder/'manifest.json').write_text('[]')
    with pytest.raises(ValueError):
        inventory(tmp_path,tmp_path)
