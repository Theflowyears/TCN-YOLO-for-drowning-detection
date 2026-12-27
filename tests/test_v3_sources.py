from pathlib import Path
import hashlib
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import v3_sources as v
from v3_sources_sea import parse


def example(**kw):
    return dict(dict(pageid=123,url='https://upload.wikimedia.org/v.webm',credits={},
                     mime='video/webm',license='CC0',bytes=4,sha1=hashlib.sha1(b'abcd').hexdigest()),**kw)


@pytest.mark.parametrize('invalid',[dict(url='https://other.org/file.mp4'),dict(credits={'Restrictions':'personality'}),
                                     dict(license='unknown'),dict(bytes=0),dict(bytes=161<<20),dict(mime='text/html')])
def test_restrict(invalid):
    assert not v.allowed(example(**invalid))


@pytest.mark.parametrize('raw',[b'7 .4 .2 .1 .2',b'0 -1 .3 .2 .3',b'1 .2 .3 nan .2',b'0 .2 .1 .0 .1',b'4 .2 .3'])
def test_invalid_annotations(raw):
    with pytest.raises(ValueError):
        parse(raw)


def test_boxes():
    assert parse(b'0 .2 .5 .4 .3')==[[0,.2,.5,.4,.3]]
    assert parse(b'')==[]


@pytest.mark.parametrize('status',[200,206])
def test_resume(monkeypatch,tmp_path,status):
    monkeypatch.setattr(v.shutil,'disk_usage',lambda p:SimpleNamespace(free=30<<30))
    (tmp_path/'123.part').write_bytes(b'ab')
    class Response:
        status_code=status
        headers={'Content-Range':'bytes 2-3/4'}
        def __enter__(self):
            return self
        def __exit__(self,*args):
            pass
        def raise_for_status(self):
            pass
        def iter_content(self,n):
            yield b'abcd' if status==200 else b'cd'
    def get(url,headers,**kwargs):
        assert headers['Range']=='bytes=2-'
        return Response()
    monkeypatch.setattr(v.requests,'get',get)
    assert v.fetch(example(),tmp_path).read_bytes()==b'abcd'
    assert v.fetch(example(),tmp_path).read_bytes()==b'abcd'
    with pytest.raises(ValueError):
        v.fetch(example(sha1='x'),tmp_path)


@pytest.mark.parametrize('distance',[0,1,2,3,4,5,6])
def test_band_filter(distance):
    from v3_sources_similarity import find
    x=sum(1<<(i*12) for i in range(distance))
    hits=list(find([('old','a',0,False),('new','b',x,True)]))
    assert bool(hits)==(distance<=4)
    if hits:
        assert hits[0]['distance']==distance and not hits[0]['exact']


def test_exact_duplicate_even_on_hash_tie():
    from v3_sources_similarity import find
    matches=list(find([('old1','1',1,False),('old2','2',1,False),('new','2',1,True)]))
    assert matches[0]['exact'] and matches[0]['candidates']==2

@pytest.mark.parametrize('is_lfs',[False,True])
def test_upstream_files(tmp_path,is_lfs):
    from v3_sources_verify import verify_file
    p=tmp_path/'file'
    data=b'123'
    p.write_bytes(data)
    sha=hashlib.sha256(data).hexdigest()
    entry=dict(size=3,sha256=sha if is_lfs else None,blob=hashlib.sha1(b'blob 3\x00123').hexdigest())
    verify_file(p,entry,sha)
    with pytest.raises(ValueError):
        verify_file(p,entry,'changed')
    p.write_bytes(b'only two bytes')
    with pytest.raises(ValueError):
        verify_file(p,entry,sha)
