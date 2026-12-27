from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from reset_semantic_inventory import summarize, reconcile, descriptors


def test_alias_with_reordered_descriptor_fails():
    original = [("aa","dvids:okinawa_watercraft_2024","surface","drill",1)]
    stage = [("aa","dvids:921312","surface","drill",1)]
    reconcile(original,stage,stage,[0])
    with pytest.raises(ValueError):
        reconcile(original,stage,[("bb",*stage[0][1:])],[0])
    with pytest.raises(ValueError):
        reconcile(original,stage,stage*2,[0,0])


def test_role_and_group_differences_not_discarded():
    r = dict(group="a",role="proxy_float",label=1,descriptor_sha256="x")
    s = summarize([r,dict(r,group="b",role="control",label=0)])
    assert s["windows"] == 2 and s["distinct_features"] == 1
    assert s["proxy_labels"] == s["cross_label_equal_features"] == s["cross_group_equal_features"] == 1


def test_invalid_feature_rejected():
    p = dict(g=["a"],X_sw22=np.zeros((1,768)),X_sw16=np.zeros((1,768)),X_r222=np.zeros((1,512)))
    assert len(descriptors(p)) == 1
    p["X_r222"][0,0] = np.nan
    with pytest.raises(ValueError):
        descriptors(p)
