"""Read-only integration check against generated candidate corpus if locally present."""
from pathlib import Path
import sys
import json
import torch
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_mob_ssl import V, OUT, GROUP, D, sha,read


def test_mob_archive():
    report=OUT/'candidate_report.json'
    if not report.exists():
        pytest.skip('MOBDrone candidate archive not present')
    stats=read(report)
    assert stats['approved_for_quota']==0 and stats['diagnostic_only']
    assert set(stats['groups'])=={GROUP}
    assert stats['clips']==len(stats['files'])==40
    member={Path(d['member']).stem:d['sha256'] for d in read(D/'source.json')['members']}
    assert set(member)==set(stats['files'])
    seen=set()
    inputs=map(json.loads,(OUT/'candidate_windows.jsonl').read_text().splitlines())
    for name,digest in stats['files'].items():
        path=OUT/(name+'.pt')
        assert sha(path)==digest
        d=torch.load(path,weights_only=True,map_location='cpu')
        assert d['sha256']==member[name] and d['group']==GROUP
        for w in d['windows']:
            r=next(inputs)
            assert (r['sha256'],r['track'],r['frames'],r['boxes'])==(member[name],w['track'],w['frames'],list(map(list,w['boxes'])))
            assert w['view']=='aerial' and len(w['frames'])==16 and w['x'].shape==(16,32)
            assert torch.isfinite(w['x']).all()
            for i,f in enumerate(w['frames']):
                assert not any(a-d['fps']*.5<=f<b+d['fps']*.5 for a,b in d['excluded'])
                assert abs(f-w['frames'][0]-d['fps']*.1*i)<=1.001
                assert (d['sha256'],f) not in seen
                seen.add((d['sha256'],f))
    assert next(inputs,None) is None
    assert len(seen)==stats['unique_raw_frames']==stats['windows']*16
    supervised={(r['source_sha256'],i) for r in map(json.loads,(V.parent/'dual_v2/tracks.jsonl').read_text().splitlines()) for i in r['frame_ids']}
    assert seen.isdisjoint(supervised)
    prior={(r['sha256'],i) for r in map(json.loads,(V/'pretraining/candidate_windows.jsonl').read_text().splitlines()) for i in r['frames']} if (V/'pretraining/candidate_windows.jsonl').exists() else set()
    assert seen.isdisjoint(prior)

