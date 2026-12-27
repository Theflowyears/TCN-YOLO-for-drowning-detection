from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reset_crop_audit import fraction

def test_partial_wide_intersection_despite_center_outside():
    person=[.4,.4,.6,.6]
    other=[.70,.48,.8,.52]
    assert fraction(person,other,200,100,2.2)==pytest.approx(.2)
    assert fraction(person,other,200,100,1.65)==0

def test_small_crop_minimum_side():
    assert fraction([.49,.49,.51,.51],[.56,.49,.6,.5],100,100,1.65)==pytest.approx(1)

def test_distant_box():
    assert fraction([.1,.1,.3,.2],[.8,.8,.95,.95],1920,1080,2.2)==0
