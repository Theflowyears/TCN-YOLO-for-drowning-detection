from pathlib import Path
import json
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_v3 import MOB_REPORTS, mob_files, sha


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def test_mob_package_rejects_partial_and_stale(tmp_path):
    assert not list(mob_files(tmp_path))
    evidence = {}
    for name in MOB_REPORTS:
        evidence[name+'.json'] = sha(save(tmp_path/(name+'.json'),{}))
    with pytest.raises(ValueError,match='incomplete'):
        list(mob_files(tmp_path))
    save(tmp_path/'reports/mob_audit.json',dict(evidence=evidence))
    assert len(list(mob_files(tmp_path))) == len(evidence)+1
    save(tmp_path/'reports/mob_anchor.json',dict(changed=True))
    with pytest.raises(ValueError,match='changed'):
        list(mob_files(tmp_path))


def test_anchor_evidence_must_verify_both_heads(tmp_path):
    evidence = {s+'.json':sha(save(tmp_path/(s+'.json'),{})) for s in MOB_REPORTS}
    save(tmp_path/'reports/mob_audit.json',dict(evidence=evidence))
    inputs = sha(save(tmp_path/'tracking/F3_anchor/motion.json',{}))
    report = sha(save(tmp_path/'evaluation/F3_anchor/report.json',dict(checksum=inputs)))
    errors = dict(surface=[0,0], aerial=[0,0.00011])
    save(tmp_path/'reports/anchor_parity.json',dict(report=report,input=inputs,clips=23,observations=1,errors=errors))
    with pytest.raises(ValueError,match='parity'):
        list(mob_files(tmp_path))
