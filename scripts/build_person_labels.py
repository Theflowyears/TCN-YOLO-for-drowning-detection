"""Task 17：build_person_labels.py 硬链接镜像。

必须在 canonical 重建之后跑；越界/非法标签行由 parse_label_file 丢弃。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.config import ProjectPaths  # noqa: E402
from drone_rescue.data.person_mirror import build_person_mirror  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 Person 单类硬链接镜像")
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--canonical", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--subsets", nargs="*", default=None)
    args = parser.parse_args()

    paths = ProjectPaths.from_root(args.root)
    canonical = Path(args.canonical) if args.canonical else paths.canonical
    out = Path(args.out) if args.out else paths.data / "canonical_person"
    subsets = tuple(args.subsets) if args.subsets else (
        "train_local", "val_local", "test_local"
    )
    summary = build_person_mirror(canonical, out, subsets)
    (out / "mirror_summary.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "mirror_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
