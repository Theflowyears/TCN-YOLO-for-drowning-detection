import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_drone_export import family, validation, sha


def test_augmentation_group():
    assert family('P.rf.'+'0'*32+'.jpg') == family('p.rf.'+'1'*32+'.jpg')
    with pytest.raises(ValueError):
        family('P.jpg')


def test_overlap_uses_bytes_and_separates_family(tmp_path):
    paths=[tmp_path/name for name in ('one','copy','other')]
    for p,content in zip(paths,['one','one','two']):
        p.write_text(content)
    manifest=tmp_path/'v.txt'
    manifest.write_text('\n'.join(map(str,paths)))
    rows=[dict(sha256=sha(p),family='a',seen=i==0) for i,p in enumerate(paths[::2])]
    result=validation(manifest,{sha(paths[0])},rows)
    assert result['unique']==result['family_hits']==result['export_overlap']==2
    assert result['training_overlap']==1
