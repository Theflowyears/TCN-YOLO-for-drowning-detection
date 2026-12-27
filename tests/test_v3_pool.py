from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_concurrent_person import assess
from v3_ssl_pool import select


def audit(n, overlap=False, double=False):
    b=[0,0,.5,.5]
    f=list(range(16))
    w=dict(track='a',frames=f,boxes=[b]*16)
    live=[dict(frame=i,boxes={'a':b}) for i in f]
    people={str(i):[b] if i<n else [] for i in f}
    if overlap:live[0]['boxes']['b']=b
    if double:people['0'].append(b)
    return assess([w],live,people)[0]


def test_pool_minimum_person_votes():
    assert audit(12)['eligible']
    assert not audit(11)['eligible']


def test_competing_tracks_excluded():
    r=audit(16,overlap=True)
    assert not r['eligible'] and r['collisions']==1 and r['votes']==15


def test_ambiguous_person_excluded():
    r=audit(16,double=True)
    assert not r['eligible'] and r['ambiguous']==1


def test_same_raw_frame_cannot_count_twice():
    w=dict(source='s',group='g',day='d',frames=list(range(16)),track='a',votes=14)
    better=dict(w,track='b',votes=15,frames=list(range(15,31)))
    assert select([w,better],set())==[better]
    assert select([w],{'d'})==[]
    assert select([w,dict(w,group='g2',source='s2')],set(),cap=1)==[w]


def test_video_launcher_creates_label_free_manifest(tmp_path,monkeypatch):
    import json
    import v3_video as launcher
    monkeypatch.setattr(launcher,'ROOT',tmp_path)
    source=tmp_path/'泳池 1.mp4'
    source.touch()
    def run(cmd,cwd,env,check):
        assert cwd==tmp_path and check and '--highres' in cmd
        assert cmd[2]=='joint' and cmd[4]=='cpu'
        assert json.loads(Path(cmd[6]).read_text())==[dict(video=str(source),start_frame=10,end_frame=30)]
        out=Path(cmd[8])
        out.mkdir()
        (out/'result.json').write_text(json.dumps(dict(clocks=[dict(fps=25,frames=20)],
            rows=[dict(fps=25,frame_count=20,graded=dict(events=[]))])))
    monkeypatch.setattr(launcher.subprocess,'run',run)
    assert launcher.launch(source,'cpu',10,30,True).is_file()


def test_video_launcher_blocks_modified_package(tmp_path,monkeypatch):
    import pytest
    import v3_video as launcher
    monkeypatch.setattr(launcher,'ROOT',tmp_path)
    source=tmp_path/'sample.mp4'
    source.touch()
    (tmp_path/'scripts').mkdir()
    (tmp_path/'scripts/run_v3.py').touch()
    (tmp_path/'V3_MANIFEST.json').write_text('{"files":{"scripts/run_v3.py":"changed"}}')
    with pytest.raises(ValueError,match='run_v3'):
        launcher.launch(source,'cpu')


def test_clock_checks_actual_decoded_interval(monkeypatch):
    import cv2
    import pytest
    from v3_video import check_clock

    class Capture:
        def isOpened(self):return True
        def set(self,key,value):
            self.index=value-1
            return True
        def grab(self):
            self.index+=1
            return self.index<len(times)
        def get(self,key):
            return 25 if key==cv2.CAP_PROP_FPS else times[self.index]
        def release(self):self.closed=True

    cap=Capture()
    monkeypatch.setattr(cv2,'VideoCapture',lambda _:cap)
    times=[0,40,80,121,160,680]
    assert check_clock('test',2,5)['max_error_s']==pytest.approx(.001)
    for last,reason in [(680,'偏差'),(160,'递增'),(float('nan'),'缺失')]:
        times[-1]=last
        cap.closed=False
        with pytest.raises(ValueError,match=reason):
            check_clock('test',2,None)
        assert cap.closed
    times[-1]=200
    with pytest.raises(ValueError,match='完整'):
        check_clock('test',2,7)
    assert check_clock('test',2,None)['frames']==4
    times[2:]=[69,109,149,189]
    assert check_clock('test',2,None)['start_time_s']==pytest.approx(.069)
    with pytest.raises(ValueError,match='偏差'):
        check_clock('test',1,None)
    times[2]=40
    with pytest.raises(ValueError,match='半帧'):
        check_clock('test',2,None)


def test_batch_clock_precedes_all_inference_and_checks_each_branch(monkeypatch):
    import pytest
    import v3_video as launcher
    items=[dict(video=name,start_frame=0,end_frame=5,video_sha256=name) for name in ['a','b']]
    calls=[]
    def check(path,start,end):
        calls.append(path)
        if path=='b' and len(calls)==2:
            raise ValueError('bad second clock')
        return dict(frames=5,fps=25)
    monkeypatch.setattr(launcher,'check_clock',check)
    def run(*args):
        calls.append('infer')
        return {name:dict(rows=[dict(x,frame_count=5,fps=25) for x in items])
                for name in ('motion','semantic')}
    args=({},items,None,('motion','semantic'),'cpu')
    with pytest.raises(ValueError,match='bad second clock'):
        launcher.checked_infer(run,*args)
    assert calls==['a','b']
    streams,clocks=launcher.checked_infer(run,*args)
    assert [c['video_sha256'] for c in clocks]==['a','b']
    for key,value in [('frame_count',4),('fps',26),('video_sha256','a')]:
        streams=run()
        streams['semantic']['rows'][1][key]=value
        with pytest.raises(ValueError,match='semantic'):
            launcher.checked_infer(lambda *args:streams,*args)
    streams['motion']['rows'].pop()
    with pytest.raises(ValueError,match='shorter'):
        launcher.checked_infer(lambda *args:streams,*args)


def test_replay_clock_legacy_and_misaligned(tmp_path):
    import json
    import pytest
    from v3_video import replay_clocks
    rows=[dict(video_sha256='first',fps=25,start_frame=5,frame_count=10)]
    assert replay_clocks(tmp_path,rows) is None
    dest=tmp_path/'result.json'
    dest.write_text('{}')
    assert replay_clocks(tmp_path,rows) is None
    clock=dict(video_sha256='first',fps=25,start_frame=5,end_frame=15,frames=10,
               start_time_s=.19,max_error_s=.001)
    dest.write_text(json.dumps(dict(clocks=[clock])))
    assert replay_clocks(tmp_path,rows)==[clock]
    for key,value in [('video_sha256','other'),('start_time_s',.24),('max_error_s',.04)]:
        dest.write_text(json.dumps(dict(clocks=[dict(clock,**{key:value})])))
        with pytest.raises(ValueError,match='时钟'):
            replay_clocks(tmp_path,rows)
