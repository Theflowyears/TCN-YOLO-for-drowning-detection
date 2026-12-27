import sys
from pathlib import Path

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_lifeguard import inspect_clip, split_overlap, audit


def clip(*frames):
    return '<annotations>'+''.join(
        f'<image id="{i}" width="224" height="224">'+boxes+'</image>'
        for i,boxes in enumerate(frames))+'</annotations>'


D = '<box label="drown" source="manual" xtl="0" ytl="0" xbr="224" ybr="2"/>'
S = D.replace('drown','swim')


def test_presence_runs_never_count_people():
    r = inspect_clip(clip(D+D,D+S,S,D))
    assert (r['presence_runs'],r['both'],r['multiple_drown'],r['drown']) == (2,1,1,4)
    assert r['manual_flags']==6 and r['id_flags']==r['key_flags']==0


def test_bounds():
    assert inspect_clip(clip(S,D.replace('224','225')))['invalid']==1


@pytest.mark.parametrize('bad',[clip(),clip(S).replace('swim','other'),
                                clip(D).replace('id="0"','id="1"')])
def test_bad_export(bad):
    with pytest.raises(ValueError):
        inspect_clip(bad)


def test_source_reuse():
    assert split_overlap({'-1234567890_a'},{'-1234567890_b'})==['-1234567890']
    with pytest.raises(ValueError):
        split_overlap({'a'},{'a'})


def test_reject_other_revision(tmp_path):
    path=tmp_path/'source.zip'
    path.write_bytes(b'other')
    with pytest.raises(ValueError,match='unexpected publisher'):
        audit(path)
