from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from reset_inventory import compare
from reset_people import matches

def test_screen_requires_two_distinct_hashes():
    assert not compare(['00']*5,['00']*5)
    assert not compare(['00','ff'],['00'])
    assert compare(['00','ff'],['fe','01'])

def test_same_box_cannot_validate_two_people():
    box=(0,0,1,1)
    assert matches([box,box],[box])==[]
    assert matches([box],[box,box])==[]
    assert matches([box],[box])==[(0,0)]
    assert matches([], [box])==[]
