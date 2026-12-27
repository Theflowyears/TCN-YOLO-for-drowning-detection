"""Pretrain a causal TCN to reconstruct masked motion observations."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone_rescue.temporal.tcn import TCNClassifier, WaterMotionStdKinTCN, WaterMotionKinTCN


def parse_dilations(spec: str) -> tuple[int, ...]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    try:
        values = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise ValueError("dilations must be comma-separated positive integers") from exc
    if not values or any(v < 1 for v in values):
        raise ValueError("dilations must be positive integers")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--batch',type=int,default=64)
    parser.add_argument('--mask-rate',type=float,default=.4)
    parser.add_argument('--dilations',default='1,2')
    parser.add_argument('--encoder',choices=['legacy','surface','aerial'],default='legacy')
    args = parser.parse_args()
    if args.epochs<1 or args.batch<1 or not 0<args.lr<1 or not 0<args.mask_rate<1:
        parser.error('invalid pretraining budget')
    try:
        dilations = parse_dilations(args.dilations)
    except ValueError as exc:
        parser.error(str(exc))
    torch.manual_seed(args.seed)
    pack = torch.load(args.data, map_location="cpu", weights_only=True)
    values = pack["features"].float()
    clips = [f"mobdrone:{clip}" if clip.startswith("DJI_") else clip for clip in pack["clips"]]
    assert len(clips) == len(values) and values.ndim == 3
    assert len(values) >= 100 and torch.isfinite(values).all()
    groups = [re.sub(r"m_\d+$", "m", clip) if clip.startswith("mobdrone:") else clip for clip in clips]
    domains = sorted({group.split(":", 1)[0] for group in groups})
    val_groups = set()
    for domain in domains:
        candidates = sorted({group for group in groups if group.split(":", 1)[0] == domain})
        val_groups.update(candidates[min(3, len(candidates) - 1)::12] if len(candidates) > 1 else ())
    if "validation_groups" in pack:
        val_groups = set(pack["validation_groups"])
        if not val_groups or not val_groups < set(groups):
            raise ValueError("invalid explicit source holdout")
    if pack.get("diagnostic_only"):
        from collections import Counter
        sizes = Counter(g for g in groups if g not in val_groups)
        if len(sizes) < 7 or max(sizes.values()) > .15 * sum(sizes.values()):
            raise ValueError("unbalanced source groups")
        ownership = {}
        for source, group in zip(pack["sources"], groups, strict=True):
            if ownership.setdefault(source, group) != group:
                raise ValueError("source alias conflict")
    validation = torch.tensor([group in val_groups for group in groups])
    train, val = values[~validation].to(args.device), values[validation].to(args.device)
    assert len(train) and len(val)
    features = train.shape[-1]
    models={'legacy':(TCNClassifier,128,.35),'surface':(WaterMotionStdKinTCN,24,.5),
            'aerial':(WaterMotionKinTCN,32,.4)}
    cls,width,dropout=models[args.encoder]
    if args.encoder!='legacy' and (features!=32 or pack.get('view')!=args.encoder):
        raise ValueError('encoder / view mismatch')
    model = cls(feature_dim=features,hidden_dim=width,dropout=dropout,dilations=dilations).to(args.device)
    if isinstance(model, WaterMotionStdKinTCN):
        model.fit_feature_norm(train)
    decoder = nn.Linear(model.hidden_dim, features).to(args.device)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(decoder.parameters()), lr=args.lr)
    scale = train.flatten(0, 1).std(0).clamp_min(.02)
    center = train.flatten(0, 1).mean(0)

    def objective(batch, generator):
        masked = torch.rand(batch.shape[:2], generator=generator, device=batch.device) < args.mask_rate
        masked[:, :2] = False
        masked[:, -1] = True
        observed = batch.masked_fill(masked.unsqueeze(-1), 0.)
        sequence, _ = model.encode(observed)
        target = (batch[masked] - center) / scale
        return nn.functional.smooth_l1_loss(decoder(sequence)[masked], target)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.inference_mode():
        rng = torch.Generator(device=val.device).manual_seed(486)
        initial = sum(len(b) * objective(b, rng).item() for b in val.split(args.batch)) / len(val)
    metadata = dict(diagnostic_only=bool(pack.get("diagnostic_only")), initial_loss=initial,
                    encoder=cls.__name__,hidden_dim=width,dropout=dropout,
                    validation_groups=sorted(val_groups), train_groups=sorted(set(groups)-val_groups))
    results, best = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for index in torch.randperm(len(train), device=train.device).split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(train[index], None)
            loss.backward()
            optimizer.step()
        model.eval()
        generator = torch.Generator(device=val.device).manual_seed(486)
        with torch.inference_mode():
            losses = [(len(batch), objective(batch, generator).item()) for batch in val.split(args.batch)]
        score = sum(count * loss for count, loss in losses) / len(val)
        print(epoch, round(score, 5), flush=True)
        results.append(score)
        if score < best:
            best = score
            with args.data.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            torch.save({"state_dict": {key: tensor.cpu() for key, tensor in model.state_dict().items()
                                       if key.startswith(("input_norm.", "projection.", "blocks."))},
                        **metadata, "feature_profile": pack["feature_profile"], "data_sha256": digest,
                        "train_only_norm": {k:v.cpu() for k,v in model.named_buffers()
                                            if k in ('feat_mean','feat_std')},
                        "source_groups": pack.get("source_groups", ["mobdrone:official_training"]),
                        "dilations": dilations,
                        "train_windows": len(train), "validation_windows": len(val),
                        "validation_clips": sorted({clip for clip, group in zip(clips, groups, strict=True)
                                                    if group in val_groups}), "loss": best}, args.out)
    args.out.with_suffix(".json").write_text(json.dumps({**metadata,"validation_loss": results,"seed":args.seed,"lr":args.lr,
        "batch":args.batch,"mask_rate":args.mask_rate,"dilations":list(dilations),
        "train_windows": len(train), "validation_windows": len(val), "best": best}, indent=2))


if __name__ == "__main__":
    main()
