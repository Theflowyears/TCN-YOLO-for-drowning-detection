"""Exercise the intake loop without downloads or GPU jobs."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import reset_pipeline as runner

@pytest.mark.skipif(sys.platform!='win32',reason='Windows file lock')
@pytest.mark.parametrize('changing',[True,False])
def test_new_videos_are_not_failed_attempts(tmp_path,monkeypatch,changing):
    tries=[]
    delays=[]
    monkeypatch.setattr(runner,'DIR',tmp_path)
    monkeypatch.setattr(sys,'argv',['reset_pipeline.py'])
    monkeypatch.setattr(runner.time,'sleep',delays.append)
    monkeypatch.setattr(runner,'snapshot',lambda:str(min(len(tries),6)) if changing else 'same')
    def work():
        tries.append(1)
        if len(tries)<=6:raise ValueError('unresolved intake')
    monkeypatch.setattr(runner,'run_steps',work)
    if changing:
        runner.main()
        assert not delays and (tmp_path/'checked.sha256').read_text()=='6'
    else:
        with pytest.raises(ValueError):runner.main()
        assert delays==[10,20,40] and len(tries)==4
