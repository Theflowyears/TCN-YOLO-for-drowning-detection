from pathlib import Path
import sys
from struct import pack
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_swim2_clock import timeline, validate_clock


def box(key,*items):
    data=b''.join(pack('>I',x) if isinstance(x,int) else x for x in items)
    return pack('>I4s',len(data)+8,key)+data


def movie(length=29743,samples=3589,offset=23520):
    stbl=box(b'stbl',box(b'stts',0,1,3589,1001),box(b'stsz',0,0,samples))
    media=box(b'mdia',box(b'mdhd',0,0,0,120000,3592589),box(b'hdlr',0,0,b'vide'),box(b'minf',stbl))
    edit=box(b'edts',box(b'elst',0,1,length,offset,65536))
    return box(b'moov',box(b'mvhd',0,0,0,1000),box(b'trak',edit,media))


def test_partial_leading_sample():
    assert timeline(movie())['visible']==3565


@pytest.mark.parametrize('data',[movie(samples=3588),movie(length=22000),movie(offset=0xffffffff),movie()[:-1]])
def test_reject_unexpected_timeline(data):
    with pytest.raises(ValueError):
        timeline(data)


def test_validate_both_streams(tmp_path):
    video=tmp_path/'sample.mp4'
    video.write_bytes(movie())
    fps=120000/1001
    src=dict(path=video,sha='abc',fps=fps,nframes=3589)
    row=dict(video_sha256='abc',start_frame=0,end_frame=None,fps=fps,frame_count=3565,
             tracking=[dict(frame=round(i*fps/10)) for i in range(298)])
    streams={name:dict(rows=[row.copy()]) for name in ('motion','semantic')}
    assert validate_clock(src,streams)['skipped']==24
    streams['semantic']['rows'][0]['frame_count']=3564
    with pytest.raises(ValueError,match='partial'):
        validate_clock(src,streams)
    streams['semantic']['rows'][0].update(frame_count=3565,tracking=row['tracking'][:-1])
    with pytest.raises(ValueError,match='sampling'):
        validate_clock(src,streams)
