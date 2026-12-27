"""拼接 train/val payload 并拒绝组名冲突（分组即折，冲突会静默合并两折）。"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drone_rescue.data.build import concat_payloads, subset_payload  # noqa: E402
from drone_rescue.training.train import load_feature_payload  # noqa: E402


def check_namespaces(groups_a, groups_b) -> None:
    shared = sorted(set(groups_a) & set(groups_b))
    if shared:
        raise ValueError(f"duplicate source groups across payloads: {shared[:5]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="合并若干 payload 的 train/val 行")
    parser.add_argument("--parts", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--splits", default="train,val")
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    keep = {part.strip() for part in args.splits.split(",") if part.strip()}
    # 硬闸门：test 行进训练 payload 是不可逆的泄漏，不能只靠 --splits 的默认值
    # 来挡（默认值会被操作者覆盖）。下游 scripts/train_tcn.py 完全不读 payload 的
    # splits 字段，所以泄漏一旦发生没有任何环节会发现 —— 只能在这里 raise。
    if "test" in keep:
        raise ValueError(
            "refusing to merge: the requested splits include 'test', which would "
            "admit held-out test rows into a training payload; train_tcn.py ignores "
            "the payload 'splits' field, so the leak would be silent. "
            "Use --splits train,val."
        )
    subsets = [subset_payload(load_feature_payload(Path(path)), keep)
               for path in args.parts]
    # 与**全部**已见组名比较，而不只是相邻两份：--parts ≥3 时相邻比较会漏掉
    # 第 1 与第 3 份的冲突，而那份冲突正是本函数存在的理由（静默合并两折）。
    seen: set[str] = set()
    for subset in subsets:
        check_namespaces(sorted(seen), subset["groups"])
        seen.update(subset["groups"])
    merged = concat_payloads(subsets)

    import torch

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, out)
    report = {
        "parts": args.parts,
        "splits": sorted(keep),
        "windows": len(merged["labels"]),
        "groups": len(set(merged["groups"])),
        "label_counts": {str(k): v for k, v in sorted(
            Counter(int(label) for label in merged["labels"].tolist()).items())},
        "feature_dim": int(merged["features"].shape[1]),
    }
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
