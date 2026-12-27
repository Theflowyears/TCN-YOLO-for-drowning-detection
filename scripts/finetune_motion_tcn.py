"""Fine-tune a pretrained TCN on reviewed train-only behavior windows."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone_rescue.temporal.tcn import TCNClassifier
from drone_rescue.training.train import _dense_payload, load_feature_payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--balance-groups", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    data = load_feature_payload(args.features)
    if set(data["splits"]) != {"train"}:
        raise ValueError("fine-tuning requires reviewed train-only features")
    dense, mask, frame_y, labels, lengths, groups = _dense_payload(data)
    if labels.unique().numel() != 2:
        raise ValueError("both behavior classes are required for fine-tuning")
    initial = torch.load(args.initial, map_location="cpu", weights_only=True)
    if initial["feature_profile"] != data["feature_profile"]:
        raise ValueError("pretrained feature profile does not match fine-tuning features")
    model = TCNClassifier(feature_dim=dense.shape[-1], dilations=initial["dilations"]).to(args.device)
    missing, unexpected = model.load_state_dict(initial["state_dict"], strict=False)
    if unexpected or any(key.startswith(("input_norm.", "projection.", "blocks.")) for key in missing):
        raise ValueError("pretrained TCN encoder does not match the fine-tuning model")
    inputs, masks, frames, target = [tensor.to(args.device) for tensor in (dense, mask, frame_y, labels)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0004)
    weighting = torch.bincount(target).clamp_min(1).float().reciprocal()
    class_weights = 2 * weighting / weighting.sum()
    train_keys = list(zip(groups, labels.tolist(), strict=True))
    group_counts = Counter(train_keys)
    group_weights = torch.tensor([group_counts[key] ** -.5 for key in train_keys], device=inputs.device)
    losses = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.
        for index in torch.randperm(len(inputs), device=inputs.device).split(32):
            # Random prefixes reproduce tracks that have just become visible.
            observed = lengths[index.cpu()].to(inputs.device)
            shorter = 3 + (torch.rand(len(index), device=inputs.device) * (observed - 2).clamp_min(1)).long()
            stop = torch.where(torch.rand(len(index), device=inputs.device) < .30, shorter, observed)
            current_mask = masks[index] & (torch.arange(inputs.shape[1], device=inputs.device) < stop[:, None])
            window_logits, frame_logits = model(inputs[index], current_mask)
            weights = group_weights[index] if args.balance_groups else torch.ones_like(group_weights[index])
            window_losses = nn.functional.cross_entropy(window_logits, target[index], weight=class_weights, reduction="none")
            window_weight = class_weights[target[index]] * weights
            window_loss = (window_losses * weights).sum() / window_weight.sum()
            observation_weights = weights[:, None].expand_as(current_mask)[current_mask]
            frame_target = frames[index][current_mask]
            frame_losses = nn.functional.cross_entropy(frame_logits[current_mask], frame_target, weight=class_weights,
                                                       reduction="none")
            frame_weight = class_weights[frame_target] * observation_weights
            frame_loss = (frame_losses * observation_weights).sum() / frame_weight.sum()
            loss = window_loss + .45 * frame_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += len(index) * loss.item()
        losses.append(total / len(inputs))
        print(epoch, round(losses[-1], 5), flush=True)
    with args.initial.open("rb") as handle:
        initial_sha = hashlib.file_digest(handle, "sha256").hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
                "feature_profile": data["feature_profile"], "feature_dim": dense.shape[-1],
                "window": dense.shape[1], "min_length": 3, "temperature": 1.,
                "dilations": initial["dilations"], "training_groups": sorted(set(groups) | set(initial["source_groups"])),
                "pretrained_sha256": initial_sha, "use_tcn": False}, args.out)
    args.out.with_suffix(".json").write_text(json.dumps({"windows": len(labels), "loss": losses,
        "pretrained_sha256": initial_sha, "supervised_groups": sorted(set(groups)),
        "balance_groups": args.balance_groups}, indent=2))


if __name__ == "__main__":
    main()
