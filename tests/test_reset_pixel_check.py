from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from reset_pixel_check import compare_pixels, candidates, decode


def test_native_pixel_categories():
    original = np.full((5, 8, 3), 100, np.uint8)
    assert compare_pixels(original, original.copy())["category"] == "pixel_identical"
    assert compare_pixels(original, original + 2)["category"] == "possible_reencode"
    assert compare_pixels(original, original + 4)["category"] == "weak_similarity"
    with pytest.raises(ValueError):
        compare_pixels(original, original[1:])


def test_all_pairs_both_directions_without_duplicates():
    entries = [("train","path","digest",val) for val in (1,0,15,31,255)]
    assert list(candidates(entries, {1,2})) == [(1,0,1),(1,2,4),(2,0,3),(2,3,1),(2,4,4)]


def test_decode_hash(tmp_path):
    path = tmp_path / "changed.jpg"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed image"):
        decode(path, "0"*64)
