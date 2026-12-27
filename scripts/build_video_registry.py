"""Task 21：video_registry.json 构建（显式标签 + 覆盖检查）。

多目标重建本身需要真实视频/标注，不在本脚本内自动猜标签。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.data.video_registry import (  # noqa: E402
    build_registry,
    save_registry,
    validate_coverage,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 video_registry.json（显式标签）")
    parser.add_argument("--videos", required=True, help="视频根目录")
    parser.add_argument("--entries", required=True, help="显式登记 JSON list")
    parser.add_argument("--out", default="data/manifests/video_registry.json")
    parser.add_argument("--allow-missing", action="store_true",
                        help="允许未登记视频（默认拒绝，避免静默丢弃）")
    args = parser.parse_args()

    videos_root = Path(args.videos)
    entries = json.loads(Path(args.entries).read_text(encoding="utf-8"))
    registry = build_registry(entries, videos_root=videos_root)
    if not args.allow_missing:
        validate_coverage(videos_root, registry)
    save_registry(registry, Path(args.out))
    print(json.dumps(registry, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
