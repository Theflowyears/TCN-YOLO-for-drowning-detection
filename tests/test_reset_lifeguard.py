from pathlib import Path
import sys
from xml.etree.ElementTree import Element,SubElement
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reset_lifeguard import runs

def test_truncation_and_person_competition():
    frames=[]
    for i in range(97):
        f=Element('image',id=str(i),width='30',height='30')
        SubElement(f,'box',xtl='1',ytl='1',xbr='10',ybr='10',label='drown',occluded='0')
        frames.append(f)
    assert len(list(runs(frames)))==1
    SubElement(frames[48],'box')
    assert [len(x) for x in runs(frames)]==[48,48]
    frames[50][0].set('occluded','1')
    assert [len(x) for x in runs(frames)]==[48]
    frames[20][0].set('label','swim')
    assert not list(runs(frames))
