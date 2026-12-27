"""Fine-tune the causal motion TCN with same-source pair ranking and nuisance consistency."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone_rescue.calibration import fit_temperature
from drone_rescue.temporal.motion import MOTION_PROFILE, MULTIMODAL_DIM, MULTIMODAL_PROFILE
from drone_rescue.temporal.tcn import (
    MotionEnsemble, TCNClassifier, WaterMotionKinTCN, WaterMotionStdKinTCN, WaterMotionTCN,
)
from drone_rescue.training.train import _dense_payload, load_feature_payload
from drone_rescue.training.paired import source_pairs, balanced_weights, rank_loss


def perturb(x):
    # One nuisance change per track. Preserve foreground-water contrast and physical motion.
    noise = torch.rand(len(x), 1, 4, device=x.device) - .5
    out = x.clone()
    out[..., 2:4] = (x[..., 2:4] + .36 * noise[..., :1]).clamp(0, 1)
    out[..., 1] = (x[..., 1] + .28 * noise[..., 1]).clamp(0, 1)
    out[..., 30] = (x[..., 30] + .7 * noise[..., 2]).clamp(0, 1)
    out[..., 4:8] *= 1 + .6 * noise[..., 3:]
    if x.shape[-1] == MULTIMODAL_DIM:
        out[..., 44:] += 0.02 * torch.randn_like(x[..., 44:])
    return out


def _load_encoder_weights(net, enc_state):
    if net.feature_dim == 32:
        missing, extra = net.load_state_dict(enc_state, strict=False)
        if extra or any(k.startswith(("blocks.", "input_norm.", "projection.")) for k in missing):
            raise ValueError("encoder mismatch")
        return
    block_state = {k: v for k, v in enc_state.items() if k.startswith("blocks.")}
    if not block_state:
        raise ValueError("encoder missing blocks")
    net.load_state_dict(block_state, strict=False)
    with torch.no_grad():
        net.input_norm.weight[:32].copy_(enc_state["input_norm.weight"])
        net.input_norm.bias[:32].copy_(enc_state["input_norm.bias"])
        net.projection.weight[:, :32, :].copy_(enc_state["projection.weight"])
        net.projection.bias.copy_(enc_state["projection.bias"])


def soft_balanced_weights(groups, labels, power: float = 0.7, min_count: int = 12):
    """Draw classes equally while tempering huge and tiny group weights."""
    keys = list(zip(groups, labels, strict=True))
    counts = Counter(keys)
    raw = [1.0 / (max(counts[k], min_count) ** power) for k in keys]
    cls_totals = {0: 0.0, 1: 0.0}
    for w, (_, lbl) in zip(raw, keys, strict=True):
        cls_totals[int(lbl)] += w
    return torch.tensor([
        w / max(cls_totals[int(lbl)], 1e-12) * 0.5
        for w, (_, lbl) in zip(raw, keys, strict=True)
    ], dtype=torch.float32)


def fit_logit_bias(logits, labels) -> float:
    """Fit a scalar logit bias maximizing balanced accuracy (closest to 0 on ties)."""
    arr = np.asarray(logits, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos = y == 1
    neg = y == 0
    if not pos.any() or not neg.any():
        return 0.0
    best_score = -1.0
    best_bias = 0.0
    for bias in np.linspace(-3.0, 3.0, 121):
        pred = (arr + bias) >= 0.0
        bacc = 0.5 * (float((pred & pos).sum()) / pos.sum() + float((~pred & neg).sum()) / neg.sum())
        score = bacc - abs(float(bias)) * 1e-4
        if score > best_score:
            best_score = score
            best_bias = float(round(float(bias), 4))
    return best_bias


def apply_logit_bias(net, bias: float) -> None:
    """Shift binary decision boundary in net.head[-1].bias without changing architecture."""
    if not bias:
        return
    with torch.no_grad():
        net.head[-1].bias[1] += float(bias)


def _state_sha256(state_dict: dict) -> str:
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in sorted(state_dict.items())}, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def training_targets(targets, valid, endpoint):
    if not endpoint:
        return targets.masked_fill(~valid,0).amax(1).long(),valid
    idx=(valid.long()*torch.arange(valid.shape[1],device=valid.device)).amax(1)
    labels=targets.gather(1,idx[:,None]).squeeze(1)
    step_mask=valid & (targets!=-100)
    if (labels<0).any() or (valid.sum(1)<3).any():
        raise ValueError('unlabeled endpoint or too few observations')
    return labels.long(),step_mask


def _train_motion_net(
    x, mask, frames, y, lengths, groups, enc, *,
    model_type, epochs, lr, label_smoothing, seed, device,
    weight_decay=.02, dropout=.35, pos_weight=1., steps_per_epoch=0,
    cos_lr=False, modality_dropout=0., zero_app=False,
    feature_noise=0., time_mask=0., group_balanced=False,
    hidden_dim=128, layers=3, no_perturb=False, log_losses=False, endpoint=False,
):
    pairs = source_pairs(groups, y.tolist())
    if not no_perturb and not pairs:
        raise ValueError("at least one source with both labels is required")
    torch.manual_seed(seed)
    dilations = tuple(enc["dilations"]) if enc is not None else tuple(2 ** i for i in range(layers))
    net = model_type(
        feature_dim=x.shape[-1], hidden_dim=hidden_dim, layers=len(dilations),
        dilations=dilations, dropout=dropout,
    )
    if enc is not None:
        if hidden_dim != enc.get('hidden_dim',128):
            raise ValueError("encoder initialization width mismatch")
        if enc.get('encoder') not in (None,'TCNClassifier',model_type.__name__):
            raise ValueError("incompatible motion transform")
        _load_encoder_weights(net, enc["state_dict"])
    net.to(device)
    x, mask, frames, y = [t.to(device) for t in (x, mask, frames, y)]
    if zero_app and x.shape[-1] == MULTIMODAL_DIM:
        x = x.clone()
        x[..., 44:] = 0.
    if isinstance(net, WaterMotionStdKinTCN):
        net.fit_feature_norm(x, mask)
    if no_perturb:
        n1 = max(float((y == 1).sum().item()), 1.0)
        n0 = max(float((y == 0).sum().item()), 1.0)
        ce_weight = torch.tensor([0.5 / n0 * len(y), (0.5 / n1 * len(y)) * pos_weight], device=device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs)) if cos_lr else None
        losses = []
        for epoch in range(epochs):
            net.train()
            total = []
            perm = torch.randperm(len(y), device=device)
            for start in range(0, len(y), 64):
                bi = perm[start : start + 64]
                ln = lengths[bi.cpu()]
                end = torch.where(torch.rand(len(ln)) < .35, 3 + (torch.rand(len(ln)) * (ln - 2).clamp_min(1)).long(), ln)
                bm = mask[bi] & (torch.arange(x.shape[1], device=device) < end.to(device)[:, None])
                if endpoint:
                    bm=mask[bi]
                bx = x[bi]
                bf = frames[bi]
                if feature_noise > 0:
                    bx = bx + float(feature_noise) * torch.randn_like(bx) * bm.unsqueeze(-1).to(bx.dtype)
                logits, local = net(bx, bm)
                lbl,supervised = training_targets(bf,bm,endpoint)
                cls = F.cross_entropy(logits, lbl, weight=ce_weight, label_smoothing=label_smoothing)
                step = F.cross_entropy(local[supervised], bf[supervised], weight=ce_weight, label_smoothing=label_smoothing)
                loss = cls + .4 * step
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
                optimizer.step()
                total.append(loss.detach())
            if scheduler is not None:
                scheduler.step()
            losses.append(torch.stack(total).mean().item())
            if log_losses:
                print(epoch + 1, losses[-1], flush=True)
        return net, losses, len(pairs)

    weights = soft_balanced_weights(groups, y.tolist()) if group_balanced else balanced_weights(groups, y.tolist())
    ce_weight = torch.tensor([1., pos_weight], device=device) if pos_weight != 1. else None
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs)) if cos_lr else None
    n_steps = steps_per_epoch if steps_per_epoch > 0 else max(1, (len(y) + 31) // 32)
    losses = []
    for epoch in range(epochs):
        net.train()
        total = []
        for _ in range(n_steps):
            ids = torch.multinomial(weights, 24, replacement=True).tolist()
            for p in torch.randint(len(pairs), (4,)):
                ids.extend(pool[torch.randint(len(pool), ()).item()] for pool in pairs[p])
            n = lengths[ids]
            end = torch.where(torch.rand(len(n)) < .35, 3 + (torch.rand(len(n)) * (n - 2)).long(), n)
            m = mask[ids] & (torch.arange(x.shape[1], device=x.device) < end.to(x.device)[:, None])
            if endpoint:
                m=mask[ids]
                if time_mask:
                    raise ValueError('V3 uses observed gaps, disable artificial time masking')
            raw = x[ids]
            if time_mask > 0 or feature_noise > 0 or (modality_dropout > 0 and raw.shape[-1] == MULTIMODAL_DIM):
                raw = raw.clone()
            if time_mask > 0:
                m = m.clone()
                vlen = m.sum(1)
                t_idx = torch.arange(raw.shape[1], device=raw.device)
                for row_i in range(len(raw)):
                    ln = int(vlen[row_i].item())
                    if ln > 4 and torch.rand(()) < 0.5:
                        span = min(ln - 3, max(1, int(ln * float(torch.rand(()) * time_mask))))
                        s0 = int(torch.randint(0, max(1, ln - span + 1), ()).item())
                        drop_t = (t_idx >= s0) & (t_idx < s0 + span)
                        m[row_i, drop_t] = False
                        raw[row_i, drop_t] = 0.
            if feature_noise > 0:
                raw = raw + float(feature_noise) * torch.randn_like(raw) * m.unsqueeze(-1).to(raw.dtype)
            if modality_dropout > 0 and raw.shape[-1] == MULTIMODAL_DIM:
                drop = torch.rand(len(raw), 1, 1, device=raw.device) < modality_dropout
                raw[..., 44:] = raw[..., 44:].masked_fill(drop, 0.)
            views = torch.cat((raw, perturb(raw)))
            valid = m.repeat(2, 1)
            targets = frames[ids].repeat(2, 1)
            logits, local = net(views, valid)
            labels,supervised = training_targets(targets,valid,endpoint)
            a, b = logits.chunk(2)
            cls = F.cross_entropy(logits, labels, weight=ce_weight, label_smoothing=label_smoothing)
            step = F.cross_entropy(local[supervised], targets[supervised], weight=ce_weight, label_smoothing=label_smoothing)
            consistency = F.mse_loss(a.softmax(1), b.softmax(1))
            # Only compare pairs whose observed prefixes retain the original labels.
            pair_ok = (labels[24:32].reshape(-1, 2) == labels.new_tensor([1, 0])).all(1)
            pair_rows = ((a[24:] + b[24:]) / 2).reshape(-1, 2, 2)[pair_ok]
            rank = rank_loss(pair_rows.flatten(0, 1)) if len(pair_rows) else 0.
            loss = cls + .4 * step + .35 * rank + .5 * consistency
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            optimizer.step()
            total.append(loss.detach())
        if scheduler is not None:
            scheduler.step()
        losses.append(torch.stack(total).mean().item())
        if log_losses:
            print(epoch + 1, losses[-1], flush=True)
    return net, losses, len(pairs)


def calibrate_group_temperature_and_bias(x, mask, frames, y, lengths, groups, enc, *, model_type, epochs, lr, label_smoothing, seed, device, ensemble_seeds=(), **train_kw):
    """Fit bounded temperature and logit bias on group-heldout OOF logits when >=2 pos and neg groups exist."""
    pos_groups = sorted({g for g, label in zip(groups, y.tolist(), strict=True) if label == 1})
    neg_groups = sorted({g for g, label in zip(groups, y.tolist(), strict=True) if label == 0})
    if len(pos_groups) < 2 or len(neg_groups) < 2:
        return 1.0, 0.0, "skipped_insufficient_groups"
    k = min(3, len(pos_groups), len(neg_groups))
    fold_of = {g: i % k for i, g in enumerate(pos_groups)}
    other = [g for g in sorted(set(groups)) if g not in fold_of]
    for i, g in enumerate(other):
        fold_of[g] = i % k
    oof_logits, oof_labels = [], []
    zero_app = bool(train_kw.get("zero_app"))
    seeds_to_run = tuple(ensemble_seeds) if ensemble_seeds else (seed,)
    for fold in range(k):
        tr = [i for i, g in enumerate(groups) if fold_of[g] != fold]
        va = [i for i, g in enumerate(groups) if fold_of[g] == fold]
        if not tr or not va:
            return 1.0, 0.0, "skipped_insufficient_groups"
        tr_groups = [groups[i] for i in tr]
        if not train_kw.get("no_perturb") and not source_pairs(tr_groups, y[tr].tolist()):
            return 1.0, 0.0, "skipped_insufficient_groups"
        member_logits = []
        for s_val in seeds_to_run:
            net, _, _ = _train_motion_net(
                x[tr], mask[tr], frames[tr], y[tr], lengths[tr], tr_groups, enc,
                model_type=model_type, epochs=epochs, lr=lr, label_smoothing=label_smoothing, seed=s_val, device=device, **train_kw,
            )
            net.eval()
            with torch.inference_mode():
                vx = x[va].to(device)
                if zero_app and vx.shape[-1] == MULTIMODAL_DIM:
                    vx = vx.clone()
                    vx[..., 44:] = 0.
                logits, _ = net(vx, mask[va].to(device))
                member_logits.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
        avg_logits = np.mean(member_logits, axis=0)
        oof_logits.extend(avg_logits.tolist())
        oof_labels.extend(y[va].tolist())
    if len(oof_labels) < 4 or len(set(oof_labels)) < 2:
        return 1.0, 0.0, "skipped_insufficient_groups"
    fitted_t = min(4.0, max(1.0, float(fit_temperature(oof_logits, oof_labels))))
    fitted_b = fit_logit_bias(oof_logits, oof_labels)
    return fitted_t, fitted_b, f"group_oof_{k}fold"


def calibrate_group_temperature(x, mask, frames, y, lengths, groups, enc, *, model_type, epochs, lr, label_smoothing, seed, device, **train_kw):
    fitted_t, _, method = calibrate_group_temperature_and_bias(
        x, mask, frames, y, lengths, groups, enc,
        model_type=model_type, epochs=epochs, lr=lr, label_smoothing=label_smoothing, seed=seed, device=device, **train_kw,
    )
    return fitted_t, method


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--initial", type=Path, default=None)
    parser.add_argument("--no-initial", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ensemble-seeds", default="", help="Optional comma-separated seeds for MotionEnsemble")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--branch", choices=("all", "aerial", "surface"), default="all")
    parser.add_argument("--relative", action="store_true")
    parser.add_argument("--relative-kin", action="store_true")
    parser.add_argument("--relative-kin-std", action="store_true")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--no-perturb", action="store_true")
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--label-smoothing", type=float, default=.08)
    parser.add_argument("--weight-decay", type=float, default=.02)
    parser.add_argument("--dropout", type=float, default=.35)
    parser.add_argument("--pos-weight", type=float, default=1.)
    parser.add_argument("--steps-per-epoch", type=int, default=0)
    parser.add_argument("--cos-lr", action="store_true")
    parser.add_argument("--modality-dropout", type=float, default=0.)
    parser.add_argument("--zero-app", action="store_true")
    parser.add_argument("--feature-noise", type=float, default=0.)
    parser.add_argument("--time-mask", type=float, default=0.)
    parser.add_argument("--group-balanced", action="store_true")
    parser.add_argument("--calibrate-temperature", action="store_true")
    parser.add_argument("--calibrate-bias", action="store_true")
    parser.add_argument("--legacy-group-routing", action="store_true", help="reproduce old checkpoints only")
    args = parser.parse_args()
    if args.epochs < 1 or not 0.0 <= args.label_smoothing < 0.5:
        parser.error("epochs must be positive and label-smoothing in [0, 0.5)")
    if args.initial is None and not args.no_initial:
        parser.error("provide --initial or --no-initial")
    torch.manual_seed(args.seed)
    data = load_feature_payload(args.features)
    if 'transfer' in data:
        proof=data['transfer']
        if (not args.initial or args.no_initial or args.branch!='surface' or not args.relative_kin_std
            or args.seed!=proof['seed'] or hashlib.sha256(args.initial.read_bytes()).hexdigest()!=proof['initial_sha256']):
            raise ValueError('verified transfer requires matching E23d initialization')
    enc = None if (args.no_initial or args.initial is None) else torch.load(args.initial, map_location="cpu", weights_only=True)
    profile = data["feature_profile"]
    if set(data["splits"]) != {"train"} or profile not in (MOTION_PROFILE, MULTIMODAL_PROFILE):
        raise ValueError("requires train-only motion windows")
    if enc is not None and (enc["feature_profile"] != MOTION_PROFILE or not enc["source_groups"]):
        raise ValueError("incompatible encoder with missing provenance")
    x, mask, frames, y, lengths, groups = _dense_payload(data)
    if args.branch != "all":
        views = data.get("views")
        if views is None and args.legacy_group_routing:
            views = ["aerial" if g.startswith("mobdrone:") else "surface" for g in groups]
        if not views or len(views) != len(groups) or not set(views) <= {"aerial", "surface"}:
            raise ValueError("explicit per-window views required")
        keep = [i for i, view in enumerate(views) if view == args.branch]
        if not keep:
            raise ValueError("no windows for requested view")
        x, mask, frames, y, lengths = [v[keep] for v in (x, mask, frames, y, lengths)]
        groups = [groups[i] for i in keep]
    expected_dim = MULTIMODAL_DIM if profile == MULTIMODAL_PROFILE else 32
    if expected_dim != x.shape[-1] or lengths.min() < 3:
        raise ValueError(f"expected {expected_dim} features and at least three observations per track")
    model_type = (
        WaterMotionStdKinTCN if args.relative_kin_std
        else (WaterMotionKinTCN if args.relative_kin else (WaterMotionTCN if args.relative else TCNClassifier))
    )
    motion_transform = (
        "relative_water_kin_std" if args.relative_kin_std
        else ("relative_water_kin" if args.relative_kin else ("relative_water" if args.relative else None))
    )
    train_kw = dict(
        endpoint=data.get('label_mode')=='endpoint_v3',
        weight_decay=args.weight_decay, dropout=args.dropout, pos_weight=args.pos_weight,
        steps_per_epoch=args.steps_per_epoch, cos_lr=args.cos_lr,
        modality_dropout=args.modality_dropout, zero_app=args.zero_app,
        feature_noise=args.feature_noise, time_mask=args.time_mask,
        group_balanced=args.group_balanced, hidden_dim=args.hidden_dim,
        layers=args.layers, no_perturb=args.no_perturb,
    )
    ens_seeds = tuple(int(s.strip()) for s in args.ensemble_seeds.split(",") if s.strip())
    if ens_seeds:
        if not 2 <= len(ens_seeds) <= 5:
            parser.error("--ensemble-seeds requires 2 to 5 seeds")
        members = []
        losses = []
        pair_sources = 0
        for idx, s_val in enumerate(ens_seeds):
            m_net, m_loss, p_src = _train_motion_net(
                x, mask, frames, y, lengths, groups, enc,
                model_type=model_type, epochs=args.epochs, lr=args.lr,
                label_smoothing=args.label_smoothing, seed=s_val, device=args.device,
                log_losses=(idx == 0), **train_kw,
            )
            members.append(m_net)
            losses = m_loss
            pair_sources = p_src
        net = MotionEnsemble(members)
        dilations = members[0].dilations
        member_sha256 = [_state_sha256(m.state_dict()) for m in members]
    else:
        net, losses, pair_sources = _train_motion_net(
            x, mask, frames, y, lengths, groups, enc,
            model_type=model_type, epochs=args.epochs, lr=args.lr,
            label_smoothing=args.label_smoothing, seed=args.seed, device=args.device,
            log_losses=True, **train_kw,
        )
        dilations = net.dilations
        member_sha256 = []
    if args.calibrate_temperature or args.calibrate_bias:
        fitted_t, fitted_b, cal_method = calibrate_group_temperature_and_bias(
            x, mask, frames, y, lengths, groups, enc,
            model_type=model_type, epochs=args.epochs, lr=args.lr,
            label_smoothing=args.label_smoothing, seed=args.seed, device=args.device,
            ensemble_seeds=ens_seeds, **train_kw,
        )
        temperature = fitted_t if args.calibrate_temperature else 1.0
        logit_bias = fitted_b if args.calibrate_bias else 0.0
        temp_method = cal_method
        if logit_bias:
            if isinstance(net, MotionEnsemble):
                for m_sub in net.members:
                    apply_logit_bias(m_sub, logit_bias)
            else:
                apply_logit_bias(net, logit_bias)
    else:
        temperature, logit_bias, temp_method = 1.0, 0.0, "disabled"
    enc_groups = set(enc["source_groups"]) if enc is not None else set()
    meta = dict(label_mode=data.get('label_mode','any_frame'),feature_profile=profile, feature_dim=expected_dim, window=x.shape[1], min_length=3,
                diagnostic_only=bool(data.get('diagnostic_only') or (enc and enc.get('diagnostic_only'))),
                hidden_dim=args.hidden_dim, layers=args.layers, no_perturb=args.no_perturb,
                temperature=temperature, logit_bias=logit_bias, temperature_method=temp_method,
                label_smoothing=args.label_smoothing, dropout=args.dropout, weight_decay=args.weight_decay,
                pos_weight=args.pos_weight, group_balanced=args.group_balanced,
                feature_noise=args.feature_noise, time_mask=args.time_mask,
                dilations=dilations, seed=args.seed, epochs=args.epochs,
                ensemble_size=len(ens_seeds) if ens_seeds else 1,
                member_sha256=member_sha256,
                training_groups=sorted(set(groups) | enc_groups),
                initial_sha256=hashlib.sha256(args.initial.read_bytes()).hexdigest() if (enc is not None and args.initial) else None,
                features_sha256=hashlib.sha256(args.features.read_bytes()).hexdigest(),
                windows=len(x), pair_sources=pair_sources, loss=losses, branch=args.branch, learning_rate=args.lr,
                motion_transform=motion_transform)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(meta, state_dict=net.cpu().state_dict()), args.out)
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
