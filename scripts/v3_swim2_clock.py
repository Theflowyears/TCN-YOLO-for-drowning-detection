"""Validate the simple single-video, single-edit MP4 timeline used by SWIM2."""
import mmap
from struct import unpack_from


def children(data, start, end, kind):
    while start < end:
        if end-start < 8:
            raise ValueError('incomplete MP4 box')
        size,key=unpack_from('>I4s',data,start)
        header=8
        if size==1:
            if end-start<16:
                raise ValueError('missing extended size')
            size,=unpack_from('>Q',data,start+8)
            header=16
        if size==0:
            size=end-start
        if size<header or start+size>end:
            raise ValueError('invalid MP4 extent')
        if key==kind:
            yield start+header,start+size
        start+=size


def timeline(data):
    def one(parent,kind):
        bounds,=children(data,*parent,kind)
        return bounds
    def words(parent,kind,n):
        left,right=one(parent,kind)
        if right-left<4*n:
            raise ValueError('truncated timing header')
        return unpack_from('>'+str(n)+'I',data,left)
    movie=one((0,len(data)),b'moov')
    v,_,_,movie_rate=words(movie,b'mvhd',4)
    tracks=[]
    for track in children(data,*movie,b'trak'):
        media=one(track,b'mdia')
        if words(media,b'hdlr',3)[2]==int.from_bytes(b'vide','big'):
            tracks.append((track,media))
    (track,media),=tracks
    m,_,_,rate,duration=words(media,b'mdhd',5)
    e,edits,length,offset,speed=words(one(track,b'edts'),b'elst',5)
    table=one(one(media,b'minf'),b'stbl')
    s,runs,count,step=words(table,b'stts',4)
    z,_,samples=words(table,b'stsz',3)
    if (v or m or e or s or z or edits!=1 or speed!=65536 or not step or runs!=1 or
            not rate or not movie_rate or count!=samples or count*step!=duration or
            offset>=duration or not length or list(children(data,*table,b'ctts'))):
        raise ValueError('unsupported SWIM2 timeline')
    skip=(offset+step-1)//step
    visible=count-skip
    if visible<1 or abs(length*rate-(duration-offset)*movie_rate)>step*movie_rate:
        raise ValueError('unexpected edit end')
    return dict(fps=rate/step,encoded=count,skipped=skip,visible=visible,
                media_offset=offset,media_rate=rate,sample_duration=step)


def validate_clock(src,streams):
    with open(src['path'],'rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
        clock=timeline(data)
    if src['nframes']!=clock['encoded'] or abs(src['fps']-clock['fps'])>1e-5:
        raise ValueError('registry clock mismatch')
    for name in ('motion','semantic'):
        row,=streams[name]['rows']
        if (row['video_sha256']!=src['sha'] or row['start_frame']!=0 or row['end_frame'] is not None
                or row['frame_count']!=clock['visible'] or abs(row['fps']-clock['fps'])>1e-5):
            raise ValueError('partial video '+name)
        ticks=[x['frame'] for x in row['tracking']]
        expected=[]
        while (f:=round(len(expected)*(clock['fps']/10)))<clock['visible']:
            expected.append(f)
        if ticks!=expected:
            raise ValueError('incorrect sampling '+name)
    return clock
