"""Task 22：跟踪机制度量脚本（只验机制，不主张精度）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.config import ProjectPaths  # noqa: E402
from drone_rescue.data.manifest import load_annotated_frames  # noqa: E402
from drone_rescue.tracking.mechanics import measure_tracking  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="跟踪机制度量（类别变化 / 空洞）")
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--gate", type=float, default=0.15)
    parser.add_argument("--max-gap", type=int, default=3)
    parser.add_argument("--min-frames", type=int, default=4)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    paths = ProjectPaths.from_root(args.root)
    manifest = Path(args.manifest) if args.manifest else (
        paths.manifests / "canonical_manifest.jsonl"
    )
    frames = load_annotated_frames(manifest)
    if not frames:
        raise SystemExit(f"no annotated frames in {manifest}")
    result = measure_tracking(
        frames,
        iou_threshold=args.gate,
        max_gap=args.max_gap,
        min_frames=args.min_frames,
    )
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
