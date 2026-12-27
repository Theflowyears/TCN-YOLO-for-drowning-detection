"""Train leak-free 2048-d Swin3D-T + R2Plus1D-18 video clip classifiers and evaluate 5-fold group OOF."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from drone_rescue.temporal.video_clip import (
    VIDEO_CLIP_DIM, VIDEO_CLIP_PROFILE, VIDEO_CLIP_WINDOW, VideoClipClassifier,
)
from scripts.eval_tcn_group_oof import assign_group_folds, compute_binary_metrics
from scripts.historical_holdouts import identity, protection
from scripts.train_paired_motion import fit_logit_bias


def load_blocked_groups() -> set[str]:
    """Union historical holdouts, blind_test_candidate DVIDS, and dvids:743305."""
    arch = protection(ROOT / "outputs/joint", [])
    inv_path = ROOT / "outputs/experiments/joint_1215/dvids_triage/inventory.json"
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    blind = {identity(r["group"]) for r in inv["rows"] if r.get("bucket") == "blind_test_candidate"}
    blocked = set(arch["blocked"]["group"]) | blind | {identity("dvids:743305")}
    if len(blocked) < 48:
        raise ValueError(f"expected >= 48 blocked groups, got {len(blocked)}")
    return blocked


def fit_paired_linear(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: list[str],
    *,
    wd: float = 0.40,
    pair_w: float = 0.6,
    steps: int = 400,
    lr: float = 0.05,
    device: str = "cuda:0",
    seed: int = 42,
) -> torch.nn.Linear:
    """Fit a paired binary linear head with soft group balancing and within-group margin loss."""
    torch.manual_seed(seed)
    cnt = Counter(zip(g_tr, y_tr.tolist(), strict=True))
    raw_w = np.array(
        [1.0 / (max(cnt[(gi, int(yi))], 2) ** 0.7) for gi, yi in zip(g_tr, y_tr, strict=True)],
        dtype=np.float32,
    )
    for c in (0, 1):
        raw_w[y_tr == c] /= max(float(raw_w[y_tr == c].sum()), 1e-9)
    raw_w *= 0.5 * len(y_tr)

    by_g = defaultdict(lambda: ([], []))
    for i, (gi, yi) in enumerate(zip(g_tr, y_tr, strict=True)):
        by_g[gi][int(yi)].append(i)
    pi, ni = [], []
    for _, (neg_list, pos_list) in by_g.items():
        if pos_list and neg_list:
            for p_idx in pos_list:
                for n_idx in neg_list:
                    pi.append(p_idx)
                    ni.append(n_idx)

    xt = torch.from_numpy(x_tr).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    wt = torch.from_numpy(raw_w).to(device)
    pit = torch.tensor(pi, dtype=torch.long, device=device) if pi else None
    nit = torch.tensor(ni, dtype=torch.long, device=device) if ni else None

    net = torch.nn.Linear(x_tr.shape[1], 1).to(device)
    torch.nn.init.zeros_(net.weight)
    torch.nn.init.zeros_(net.bias)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        lg = net(xt).squeeze(-1)
        loss = (F.binary_cross_entropy_with_logits(lg, yt, reduction="none") * wt).mean()
        if pit is not None and pair_w > 0:
            loss = loss + pair_w * F.softplus(-(lg[pit] - lg[nit]) + 0.5).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def evaluate_scale_oof(
    x: np.ndarray,
    y: np.ndarray,
    g: list[str],
    v: list[str],
    *,
    wd: float,
    pair_w: float,
    steps: int,
    lr: float,
    device: str,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Strict 5-fold group OOF with inner 3-fold bias calibration per outer fold."""
    fold_of, k = assign_group_folds(g, y.tolist(), 5)
    oof_lg = np.zeros(len(y), dtype=np.float64)
    oof_p = np.zeros(len(y), dtype=np.float64)
    for fd in range(k):
        tr = [j for j, gi in enumerate(g) if fold_of[gi] != fd]
        va = [j for j, gi in enumerate(g) if fold_of[gi] == fd]
        clf = fit_paired_linear(
            x[tr], y[tr], [g[j] for j in tr], wd=wd, pair_w=pair_w, steps=steps, lr=lr, device=device,
        )
        g_tr = [g[j] for j in tr]
        in_f, ik = assign_group_folds(g_tr, y[tr].tolist(), 3)
        in_lg = np.zeros(len(tr), dtype=np.float64)
        for ifd in range(ik):
            itr = [tr[j] for j, gi in enumerate(g_tr) if in_f[gi] != ifd]
            iva_l = [j for j, gi in enumerate(g_tr) if in_f[gi] == ifd]
            iclf = fit_paired_linear(
                x[itr], y[itr], [g[j] for j in itr], wd=wd, pair_w=pair_w, steps=steps, lr=lr, device=device,
            )
            with torch.inference_mode():
                in_lg[iva_l] = iclf(torch.from_numpy(x[[tr[j] for j in iva_l]]).to(device)).squeeze(-1).cpu().numpy()
        b_in = fit_logit_bias(in_lg, y[tr])
        with torch.inference_mode():
            lg = clf(torch.from_numpy(x[va]).to(device)).squeeze(-1).cpu().numpy()
        oof_lg[va] = lg
        oof_p[va] = 1.0 / (1.0 + np.exp(-(lg + b_in)))

    full_bias = float(fit_logit_bias(oof_lg, y))
    metrics = _view_metrics(oof_p, y, v)
    return oof_lg, oof_p, full_bias, metrics


def _view_metrics(probs: np.ndarray, y: np.ndarray, v: list[str]) -> dict:
    out = {}
    for br in ("surface", "aerial"):
        idx = [i for i, vi in enumerate(v) if vi == br]
        out[br] = compute_binary_metrics(probs[idx].tolist(), y[idx].tolist())
    out["overall"] = compute_binary_metrics(probs.tolist(), y.tolist())
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--oof-out", type=Path, required=True)
    p.add_argument("--surface-out", type=Path, required=True)
    p.add_argument("--aerial-out", type=Path)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--wd", type=float, default=0.40)
    p.add_argument("--pair-w", type=float, default=0.6)
    args = p.parse_args()

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    x_sw22 = np.asarray(payload["X_sw22"], dtype=np.float32)
    x_sw16 = np.asarray(payload["X_sw16"], dtype=np.float32)
    x_r222 = np.asarray(payload["X_r222"], dtype=np.float32)
    x_all = np.concatenate((x_sw22, x_sw16, x_r222), axis=1).astype(np.float32)
    if x_all.shape[1] != VIDEO_CLIP_DIM:
        raise ValueError(f"expected {VIDEO_CLIP_DIM}-d concatenated features, got {x_all.shape[1]}")
    y = np.asarray(payload["y"], dtype=int)
    g = list(payload["g"])
    v = list(payload["v"])

    blocked = load_blocked_groups()
    overlap = {identity(gi) for gi in g} & blocked
    if overlap:
        raise ValueError(f"holdout leakage detected in training cache: {sorted(overlap)}")

    _, _, bias_joint, joint_metrics = evaluate_scale_oof(
        x_all, y, g, v, wd=args.wd, pair_w=args.pair_w, steps=400, lr=0.05, device=args.device,
    )
    head_joint = fit_paired_linear(x_all, y, g, wd=args.wd, pair_w=args.pair_w, steps=400, lr=0.05, device=args.device)

    clf = VideoClipClassifier(feature_dim=VIDEO_CLIP_DIM)
    with torch.no_grad():
        clf.head.weight.copy_(head_joint.weight.cpu())
        clf.head.bias.copy_(head_joint.bias.cpu())
        clf.logit_bias.fill_(bias_joint)

    cache_sha = hashlib.sha256(args.cache.read_bytes()).hexdigest()
    tcn_backup = args.oof_out.with_name("oof_layer2_tcn_v6.json")
    if args.oof_out.exists() and not tcn_backup.exists():
        prev_txt = args.oof_out.read_text(encoding="utf-8")
        if "swin3d_" not in prev_txt:
            shutil.copy2(args.oof_out, tcn_backup)

    oof_report = dict(
        features=str(args.cache),
        cache_sha256=cache_sha,
        feature_profile=VIDEO_CLIP_PROFILE,
        feature_dim=VIDEO_CLIP_DIM,
        clips=int(len(y)),
        positive=int(y.sum()),
        blocked_groups_checked=len(blocked),
        leakage_overlap=0,
        logit_bias=bias_joint,
        surface=joint_metrics["surface"],
        aerial=joint_metrics["aerial"],
        overall=joint_metrics["overall"],
    )
    args.oof_out.parent.mkdir(parents=True, exist_ok=True)
    args.oof_out.write_text(json.dumps(oof_report, indent=2), encoding="utf-8")

    state = {k: val.detach().cpu() for k, val in clf.state_dict().items()}
    base_meta = dict(
        feature_profile=VIDEO_CLIP_PROFILE,
        feature_dim=VIDEO_CLIP_DIM,
        window=VIDEO_CLIP_WINDOW,
        min_length=3,
        dilations=(1,),
        motion_transform=VIDEO_CLIP_PROFILE,
        temperature=1.0,
        logit_bias=bias_joint,
        weight_decay=args.wd,
        pair_weight=args.pair_w,
        ensemble_size=1,
        member_sha256=[],
        training_groups=sorted(set(g)),
        blocked_groups_checked=len(blocked),
        leakage_overlap=0,
        cache_sha256=cache_sha,
        windows=int(len(y)),
    )
    for branch_name, out_path in (("surface", args.surface_out), ("aerial", args.aerial_out)):
        if out_path is None:
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(base_meta, branch=branch_name)
        torch.save(dict(meta, state_dict=state), out_path)
        out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: oof_report[k] for k in ("clips", "positive", "surface", "aerial", "overall")}, indent=2))


if __name__ == "__main__":
    main()
