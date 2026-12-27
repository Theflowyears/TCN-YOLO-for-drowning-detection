"""Transfer COCO class-0 (person) head weights into a 1-class Ultralytics YOLO checkpoint."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
import torch.nn as nn


def build_person_1class_checkpoint(
    src_path: Path,
    out_path: Path,
    *,
    class_name: str = "Person",
    coco_class_idx: int = 0,
) -> dict:
    """Create a 1-class DetectionModel checkpoint preserving COCO person head weights."""
    ckpt = torch.load(src_path, map_location="cpu", weights_only=False)
    src_model = (ckpt.get("ema") or ckpt["model"]).float()
    dst_model = copy.deepcopy(src_model)
    dst_model.names = {0: class_name}
    if hasattr(dst_model, "yaml") and isinstance(dst_model.yaml, dict):
        dst_model.yaml = copy.deepcopy(dst_model.yaml)
        dst_model.yaml["nc"] = 1
        dst_model.yaml["names"] = {0: class_name}

    detect = dst_model.model[-1]
    sliced = []
    for head_name in ("cv3", "one2one_cv3"):
        head = getattr(detect, head_name, None)
        if head is None:
            continue
        for scale_idx, branch in enumerate(head):
            last = branch[-1]
            if not isinstance(last, nn.Conv2d) or last.out_channels <= coco_class_idx:
                raise ValueError(f"unexpected Detect.{head_name}[{scale_idx}][-1] layer: {last}")
            new_conv = nn.Conv2d(
                last.in_channels,
                1,
                kernel_size=last.kernel_size,
                stride=last.stride,
                padding=last.padding,
                dilation=last.dilation,
                groups=last.groups,
                bias=last.bias is not None,
            )
            with torch.no_grad():
                new_conv.weight.copy_(last.weight[coco_class_idx : coco_class_idx + 1])
                if last.bias is not None and new_conv.bias is not None:
                    new_conv.bias.copy_(last.bias[coco_class_idx : coco_class_idx + 1])
            branch[-1] = new_conv
            sliced.append(f"{head_name}.{scale_idx}.{len(branch) - 1}")

    detect.nc = 1
    detect.no = detect.nc + detect.reg_max * 4

    out_ckpt = {
        "model": dst_model,
        "ema": None,
        "updates": None,
        "optimizer": None,
        "train_args": {"nc": 1, "names": {0: class_name}},
        "epoch": -1,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, out_path)
    return {"sliced": sliced, "out": str(out_path), "class_name": class_name}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--class-name", default="Person")
    p.add_argument("--coco-class-idx", type=int, default=0)
    args = p.parse_args()
    info = build_person_1class_checkpoint(
        args.src, args.out, class_name=args.class_name, coco_class_idx=args.coco_class_idx,
    )
    print(info)


if __name__ == "__main__":
    main()
