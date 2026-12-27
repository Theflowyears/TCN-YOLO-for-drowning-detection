from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_pool_link import compare,seconds,youtube
from v3_split import pool_conflict,pool_exposure
from v3_pool_fetch import fetch


def test_video_id_case_and_duplicate_query():
    assert youtube('https://youtu.be/nANNAtq8Bpw')=='nANNAtq8Bpw'
    assert youtube('https://www.youtube.com/watch?v=nANNAtq8Bpw&t=1')=='nANNAtq8Bpw'
    assert youtube('https://example.org/watch?v=nANNAtq8Bpw') is None
    with pytest.raises(ValueError):
        youtube('https://www.youtube.com/watch?v=nANNAtq8Bpw&v=nANNAtq8Bpw')


@pytest.mark.parametrize('field,value',[
    ('source_url','https://youtu.be/nANNAtq8Bpw'),
    ('video_id','nannatq8bpw'),
    ('parent_url','https%3A%2F%2Fyoutu.be%2FnANNAtq8Bpw'),
    ('path','cuts/nANNAtq8Bpw_00-00-09--00-00-20.webm')])
def test_pool_exposure(field,value):
    assert pool_conflict({field:value},pool_exposure())
    assert not pool_conflict({field:'unrelated'},pool_exposure())


@pytest.mark.parametrize('start,first,reason',[
    (0,0,'left_censored'),(6,7,'left_censored'),(0,None,'no_drown_box'),
    (0,4,'within_one_second'),(0,3.9,'earlier_box'),(0,8,'later_box'),(10,10,'disjoint_intervals')])
def test_partial_boundaries(start,first,reason):
    assert compare(dict(start=5,end=10),dict(start=start,end=12,first=first,duration_error=.02))==reason


def test_discrepant_clock():
    assert seconds('01:11:09.92')==4269.92
    assert compare(dict(start=5,end=10),dict(first=5,duration_error=.2))=='clock_discrepancy'


def test_do_not_replace_cached_metadata(tmp_path):
    path=tmp_path/'metadata'
    path.write_bytes(b'other')
    with pytest.raises(ValueError):
        fetch('https://example.invalid','0'*64,path)
    assert path.read_bytes()==b'other'
