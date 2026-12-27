from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reset_fragments import fragments
from reset_progress import inspect_queue

def row(i,t='a'):
    return dict(frame=i,reason='matched',detection=dict(track_id=t,box=[0,0,1,1],confidence=.9,ambiguous=False))

def test_restart():
    seq=[row(i) for i in [0,1,2,7,8,9]]
    assert [len(p) for p in fragments(seq,{'a':{'1'}},10)]==[3,3]
    assert not list(fragments(seq,{'a':{'1','2'}},10))

def test_split():
    seq=[row(0),row(1),row(2,'b'),row(3,'b')]
    assert not list(fragments(seq,{'a':{'1'},'b':{'1'}},10))

def test_no_false_completion(tmp_path):
    base=tmp_path/'outputs/experiments/dual_v3'
    folder=base/'acquisition/reset_new'
    folder.mkdir(parents=True)
    assert inspect_queue(base)['next']=='check_intake'
    (folder/'test.mp4').write_bytes(b'no metadata')
    r=inspect_queue(base)
    assert r['broken'] and not r['training_authorized']

def test_label_only_directory_is_not_a_download(tmp_path):
    base=tmp_path/'outputs/experiments/dual_v3'
    for folder in ['reset_lifeguard','reset_collect3']:
        (base/'acquisition'/folder).mkdir(parents=True)
    (base/'acquisition/reset_collect3/queue.json').write_text('{}')
    assert inspect_queue(base)['unfinished_batches']==['reset_collect3']

def test_behavior4_and_no_blind(tmp_path):
    from reset_batches import batch_files
    for name in ('reset_collect3','behavior4','blind'):
        folder=tmp_path/name
        folder.mkdir()
        (folder/'v.mp4').touch()
    assert sorted(p.parent.name for p in batch_files(tmp_path,'*.mp4'))==['behavior4','reset_collect3']
