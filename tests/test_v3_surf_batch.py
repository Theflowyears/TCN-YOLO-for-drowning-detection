from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_surf_audit import pool_groups,read
from v3_surf_medium import frames,compare
from v3_sources_dvids import media


def test_pool_catalog():
    rows=read(Path(__file__).resolve().parents[1]/'scripts/v3_rescue_next_pool.json')
    assert len({media(r) for r in rows})==len(rows)
    sources={r['url'].split('/')[4]:r for r in rows}
    assert len(sources)==len(rows)
    batches,skipped,reserved=pool_groups(sources,sources,{'743305'},set())
    assert reserved==set(batches['200101-O-BT843'])
    assert '1025250' not in reserved
    assert set(batches['200101-O-BT843'])>={'743330','743333','741387'}
    assert skipped=={'741366','743328','743334'}
    assert sorted(batches['260930-G-TW220'])==['1025250','1025251']


def sample(start,water=True):
    scores=[([1,0,0,0,0,0,0,0] if water else [0,0,0,1,0,0,0,0])]*3
    return (dict(track=1,frames=list(range(start,start+16))),
            dict(track=1,first=start,scores=scores,context='consistent_water' if water else 'likely_other'))


def test_only_water_originals_count():
    old=frames(*zip(sample(1),sample(20,False)))
    new=frames(*zip(sample(3)))
    assert compare(old,new)==dict(added=2,lost=2,retained=14,union=18)


def test_overlap_in_rejected_window_still_invalid():
    with pytest.raises(ValueError,match='reused'):
        frames(*zip(sample(0),sample(15,False)))


def test_invalid_water_evidence():
    w,c=sample(9,False)
    c['context']='consistent_water'
    with pytest.raises(ValueError,match='wrong window'):
        frames([w],[c])
    with pytest.raises(ValueError,match='partial'):
        frames([w],[])
