import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reset_ssl_balance import folds

def test_partition():
    groups={str(i):16 for i in range(10)}
    parts=folds(groups)
    assert all(x['proxy_pass'] and not set(x['held']) & set(x['train']) for x in parts)
    assert sorted(d for x in parts for d in x['held'])==sorted(groups)
    assert not all(x['proxy_pass'] for x in folds(dict(groups,big=500)))

def test_sparse():
    assert not any(x['proxy_pass'] for x in folds({'only':1}))
