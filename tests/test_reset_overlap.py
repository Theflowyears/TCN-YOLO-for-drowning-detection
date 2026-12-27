from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reset_overlap import source_key, classify, scan


def row(hashes, sha='a', key=None):
    return dict(screen_hashes=hashes, sha256=sha, source_key=key)


def test_dvids_assembled():
    assert source_key('data/external/dvids_water_rescue/992311.assembled.mp4') == 'dvids:992311'
    assert source_key('x/reset_public/123.mp4') == 'dvids:123'
    assert source_key('x/random/123.mp4') is None


def test_mob_segments():
    assert source_key('mobdrone_sample/DJI_0915_0009_60m_5.mp4') == 'mobdrone:DJI_0915_0009_60m'


def test_group_only_and_exact():
    assert classify(row([],key='p'),row([],key='p'))=='exact'
    assert classify(row([],key='p'),row([],'b','p'))=='same_source'
    assert classify(row([]),row([],'b')) is None


def test_detailed_vs_flat():
    x=['0123456789abcdef','9abc012345678def']
    assert classify(row(x),row(x,'b'))=='suspect'
    x=['3030303030303030','3030303030303031']
    assert classify(row(x),row(x,'b'))=='weak'
    assert classify(row(x[:1]),row(x,'b')) is None


def test_changed_original_is_not_reused(tmp_path,monkeypatch):
    monkeypatch.setattr('reset_overlap.ROOT',tmp_path)
    p=tmp_path/'x.mp4'
    p.write_bytes(b'abcd')
    with pytest.raises(ValueError, match='changed input'):
        scan(p,{'x.mp4':dict(bytes=4,sha256='0'*64)})
