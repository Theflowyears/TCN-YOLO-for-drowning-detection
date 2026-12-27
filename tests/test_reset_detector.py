from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from reset_detector import compare, inspect, label_issues, label_path


def test_paths():
    assert label_path(Path("images/train/a.jpg")) == Path("labels/train/a.txt")


def test_similarity_does_not_equal_exact():
    entries = [("upstream_val", "val", "a", 0), ("train", "same", "a", 0),
               ("train", "near", "b", 15), ("train", "far", "c", 31)]
    match = compare(entries)
    assert match[1]["upstream_val_exact"] == (0, "val")
    assert match[2]["upstream_val_near"] == (4, "val")
    assert "upstream_val_near" not in match[3]
    assert "train_near" in match[1] and "train_near" in match[2]


def test_label_boundaries(tmp_path):
    label = tmp_path / "row.txt"
    assert label_issues(label) == ["missing_label"]
    label.write_text("0 0.5 0.5 1 1\n")
    assert not label_issues(label)
    label.write_text("0 0.5 0.5 1 1\n"*2 + "0 nan 0 1 1\n1 0 0 0 0\nbad")
    assert set(label_issues(label)) == {"duplicate_label","box_bounds","class_mapping","malformed"}


def test_never_approve_by_path(tmp_path):
    image = tmp_path / "images" / "a.jpg"
    label_path(image).parent.mkdir()
    label_path(image).write_text("0 0.5 0.5 1 1\n")
    row = inspect(image, "abc", {}, {})
    assert not row["approved"] and row["disposition"].startswith("check_rights")
    assert inspect(image, "abc", {}, {"project_surface_exact": (0, "val")})["disposition"] == "exclude_exact"
