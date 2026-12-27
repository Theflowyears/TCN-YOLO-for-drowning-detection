"""Task 6：构建 TCN 训练数据（特征 payload）。

输入 canonical manifest；链路走 ``data.build.build_payload_from_frames``（变长安全、
零向量拒收、运动学消费整轨预计算）。默认带 MobileNetV2 外观（D=1288），
``--appearance none`` 只出运动学 8 维（无网络/无权重时可跑通链路自检）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.config import ProjectPaths  # noqa: E402
from drone_rescue.data.build import build_payload_from_frames  # noqa: E402
from drone_rescue.data.manifest import load_annotated_frames  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 TCN 窗口与特征 payload")
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--windows-out", default=None)
    parser.add_argument("--summary-out", default=None)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--min-frames", type=int, default=4)
    parser.add_argument("--appearance", choices=["mobilenet", "none"], default="mobilenet")
    args = parser.parse_args()

    paths = ProjectPaths.from_root(args.root)
    manifest = Path(args.manifest) if args.manifest else (
        paths.manifests / "canonical_manifest.jsonl"
    )
    out = Path(args.out) if args.out else paths.tcn_data / "features.pt"
    windows_out = Path(args.windows_out) if args.windows_out else (
        paths.tcn_data / "windows.json"
    )
    summary_out = Path(args.summary_out) if args.summary_out else (
        paths.tcn_data / "build_summary.json"
    )
    if not manifest.exists():
        raise SystemExit(f"manifest not found: {manifest}")

    frames = load_annotated_frames(manifest)
    if not frames:
        raise SystemExit("no annotated frames in manifest")
    payload, windows, summary = build_payload_from_frames(
        frames,
        window=args.window,
        stride=args.stride,
        min_frames=args.min_frames,
        appearance=None if args.appearance == "none" else "mobilenet",
    )

    import torch

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    windows_out.parent.mkdir(parents=True, exist_ok=True)
    windows_out.write_text(
        json.dumps([item.to_manifest() for item in windows], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
