"""Isolated candidate intake. A hosted license hint does not certify original provenance."""
import v3_kaggle as kaggle

REF='mohamedemad711/swimmersegmnetationv2'
OUT=kaggle.OUT.parent/'swimmer_masks'


def acquire():
    from unittest.mock import patch
    with patch.object(kaggle,'OUT',OUT),patch.dict(kaggle.DATA,{REF:'CC0: Public Domain'}):
        kaggle.fetch(REF)


if __name__=='__main__':
    acquire()
