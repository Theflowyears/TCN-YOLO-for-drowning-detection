# scripts/build_seadronessee_windows.py
"""SeaDronesSee → TCN 负样本窗口（薄壳，链路复用 data.build）。

`--appearance none` 只能用于链路自检：D 会是 8 而不是 1288，与 DST1005 payload
的 feature_dim 不同，`concat_payloads` 会拒。因此训练合并前必须用
`require_appearance=True` 再跑一遍。

该脚本从人工标注框建轨。评估训练和推理的框分布差异时，可用
`build_detector_tcn_data.py --seadronessee-root ...` 在同一批帧上生成成对的建窗报告。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.data.build import build_payload_from_frames  # noqa: E402
from drone_rescue.data.seadronessee import (  # noqa: E402
    load_seadronessee_frames, require_license_record,
)

LICENSES = ROOT / "data" / "manifests" / "source_licenses.jsonl"
DEFAULT_OUT = str(ROOT / "data" / "tcn_seadronessee")


def resolve_out_dir(value) -> Path:
    path = Path(value)
    if path.name != "tcn_seadronessee":
        raise ValueError(
            f"writing outside the dedicated dir is refused: {path} (must be .../tcn_seadronessee)"
        )
    return path


def build_source_windows(
    source_root: Path,
    *,
    shards: tuple[str, ...] = ("shard_000",),
    window: int = 16,
    stride: int = 8,
    min_frames: int = 4,
    max_run_gap: int = 2,
    min_run: int = 4,
    appearance: str | None = None,
    require_appearance: bool = False,
):
    if require_appearance and appearance not in ("mobilenet",):
        raise ValueError(
            "feature_dim must match the DST1005 payload (1288): use appearance='mobilenet'"
        )
    frames = []
    for shard in shards:
        frames.extend(
            load_seadronessee_frames(
                Path(source_root), shard=shard,
                max_gap=max_run_gap, min_run=min_run,
            )
        )
    if not frames:
        raise ValueError(f"no swimmer frames under {source_root} shards={shards}")
    payload, windows, summary = build_payload_from_frames(
        frames, window=window, stride=stride, min_frames=min_frames,
        appearance=appearance,
    )
    if {item.split for item in windows} - {"train"}:
        raise ValueError("SeaDronesSee windows must be train-only")
    summary["frames"] = len(frames)
    summary["runs"] = len({item.source_group for item in frames})
    summary["window_groups"] = len(set(payload["groups"]))
    return payload, windows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 SeaDronesSee 负样本窗口")
    parser.add_argument("--source-root", default="data/external/seadronessee")
    parser.add_argument("--shards", default="shard_000", help="逗号分隔")
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--min-frames", type=int, default=4)
    parser.add_argument("--max-run-gap", type=int, default=2)
    parser.add_argument("--min-run", type=int, default=4)
    parser.add_argument("--appearance", choices=["mobilenet", "none"], default="mobilenet")
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    args = parser.parse_args()

    require_license_record(LICENSES, "SeaDronesSee")
    out_dir = resolve_out_dir(args.out_dir)

    payload, windows, summary = build_source_windows(
        Path(args.source_root),
        shards=tuple(part.strip() for part in args.shards.split(",") if part.strip()),
        window=args.window, stride=args.stride, min_frames=args.min_frames,
        max_run_gap=args.max_run_gap, min_run=args.min_run,
        appearance=None if args.appearance == "none" else "mobilenet",
        require_appearance=args.appearance == "mobilenet",
    )

    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_dir / "features.pt")
    (out_dir / "windows.json").write_text(
        json.dumps([item.to_manifest() for item in windows], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
