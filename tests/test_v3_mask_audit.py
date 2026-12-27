from io import BytesIO
from pathlib import Path
import sys
import zipfile
import pytest
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v3
from v3_mask_audit import inventory,polygon


@pytest.mark.parametrize("line", [
    "0 0 0 1 1", "1 0 0 1 1 2 2", "2 0 0 0 1 1 1",
    "0 0 0 .5 .5 1 1", "0 0 0 0 1 1 nan", "1 0 0 0 1 1 1 0",
])
def test_reject_invalid_polygon(line):
    with pytest.raises(ValueError):
        polygon(line)


def test_export_pixel_leak_without_file_or_name_match():
    im=BytesIO()
    Image.new('RGB',(640,640),'blue').save(im,'JPEG')
    with zipfile.ZipFile(BytesIO(),'w') as z:
        z.writestr('train/images/img_1_jpg.rf.a.jpg',im.getvalue())
        z.writestr('train/labels/img_1_jpg.rf.a.txt','0 0 0 0 1 1 1')
        z.writestr('train/images/img_1_jpg.rf.b.jpg',im.getvalue()+b'b')
        z.writestr('train/labels/img_1_jpg.rf.b.txt','')
        z.writestr('valid/images/img_2_jpg.rf.c.jpg',im.getvalue()+b'c')
        z.writestr('valid/labels/img_2_jpg.rf.c.txt',b'\xff')
        report=inventory(z)
    assert report['overlapping_hashes']==report['overlapping_names']==0
    assert report['overlapping_pixels']==report['similar_pairs']==1
    assert report['train_rows_with_overlap']==2
    assert report['counts']['empty']==report['counts']['nonempty_valid_geometry']==1
    assert report['shared_prefixes']['img']=={'valid':1,'train':2}


def test_pool_acquisition_does_not_start_inference(monkeypatch):
    calls=[]
    monkeypatch.setattr(run_v3,'call',lambda *args:calls.append(args))
    monkeypatch.setattr(sys,'argv',['run_v3.py','acquire','--pool'])
    run_v3.main()
    assert calls==[('v3_rescue_next','--pool'),('v3_surf_audit','--pool','--audit-only')]


def test_packaging_rejects_changed_screening_input(tmp_path):
    import json
    folder=tmp_path/'acquisition/rescue_surf'
    folder.mkdir(parents=True)
    audit=folder/'audit.json'
    audit.write_text('{}')
    (folder/'comparison.json').write_text(json.dumps({
        'code':run_v3.sha(run_v3.ROOT/'scripts/v3_surf_compare.py'),'source':run_v3.sha(audit)}))
    run_v3.verify_batch_reports(tmp_path)
    audit.write_text('{"updated":true}')
    with pytest.raises(ValueError,match='stale comparison'):
        run_v3.verify_batch_reports(tmp_path)
