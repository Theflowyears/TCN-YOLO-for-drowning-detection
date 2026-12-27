from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3_crane_audit import REGIONS,START,alerts,localize,overlaps_view,region


def test_probes_are_small_and_view_saturation_is_positional():
    assert all(not overlaps_view(region(f)) for f in REGIONS)
    assert overlaps_view([.405,.41,.98,.98])
    assert overlaps_view([0,0,1,1])
    assert not overlaps_view([.2,.2,.8,.8])


def test_localization_separates_low_confidence_tracking_and_temporal_support():
    frames=[dict(frame=round(i*(30000/1001/10)),detections=[],tracks=[]) for i in range(331)]
    by_index={r['frame']:r for r in frames}
    first,second,third=list(REGIONS)[:3]
    for f in [first,second,third]:
        by_index[f-START]['detections']=[[region(f),.07 if f==first else .4,0]]
    for f in [second,third]:
        by_index[f-START]['tracks']=[dict(track='7',box=region(f))]
    row=dict(fps=30000/1001,tracking=frames,evidence=[dict(frame=third-START,track='7',box=region(third))])
    assert localize(row)['hits']==dict(detection=3,strong_detection=2,tracking=2,evidence=1)
    frames.pop()
    with pytest.raises(ValueError,match='sampling'):
        localize(row)


def test_view_size_is_diagnostic_not_truth():
    r=dict(frame=2,track='A:4',verified=True,box=[0,0,.6,.6],match='stable')
    events=[dict(frame=2,track='A:4',level='yellow',reason='motion'),dict(level='lost')]
    report=alerts(dict(observations=[r],events=events))
    assert report['counts']=={'yellow':1,'yellow_view_size':1}
    assert report['events'][0]['verified']
