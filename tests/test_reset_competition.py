from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reset_competition import inside

def test_non_square_and_edges():
    a=[.4,.4,.6,.6]
    assert inside(a,[.49,.78,.51,.8],200,100)
    assert not inside(a,[.78,.49,.8,.51],200,100)
    assert inside([0,0,.15,.1],[.16,.12,.18,.14],100,100)
