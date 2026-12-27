"""Task 24：无头端到端烟雾 + 最短告警时长实测。

默认合成一条单 Person 轨迹、TCN 概率从第 0 帧起为 0.9；输出首个告警帧号。
与旧实现（~20 帧）对比时只陈述 ``first_alert_frame`` 的实测值，不夸大。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.inference.smoke import SmokeConfig, run_smoke  # noqa: E402
from drone_rescue.tracking.geometry import Detection  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="无头端到端烟雾测试")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--mode", choices=["person_agnostic", "legacy_3class"],
                        default="person_agnostic")
    parser.add_argument("--class-id", type=int, default=None)
    parser.add_argument("--tcn-probability", type=float, default=0.9)
    parser.add_argument("--min-credit", type=float, default=2.0)
    parser.add_argument("--min-length", type=int, default=1)
    parser.add_argument("--cooldown", type=float, default=0.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    class_id = args.class_id
    if class_id is None:
        class_id = 0 if args.mode == "person_agnostic" else 1
    probability = args.tcn_probability
    frames = [
        {
            "detections": [
                Detection(class_id, (0.10, 0.10, 0.30, 0.30), 0.95)
            ],
            "tcn_probability": probability,
        }
        for _ in range(args.frames)
    ]
    result = run_smoke(
        frames,
        SmokeConfig(
            detection_mode=args.mode,
            min_credit=args.min_credit,
            min_length=args.min_length,
            cooldown_seconds=args.cooldown,
        ),
    )
    result["reference"] = "legacy runtime first alert ~20 frames (v1); this is a headless mechanism smoke"
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
