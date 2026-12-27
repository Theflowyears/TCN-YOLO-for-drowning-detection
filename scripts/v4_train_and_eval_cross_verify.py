"""Train & evaluate V4 dual-system with Normal-Swimming Deviation Cross-Verification.

Outputs strictly under outputs/experiments/dual_v4/:
  - motion_tcn_v4_surface.pth / motion_tcn_v4_aerial.pth
  - normality_v4.pth
  - semantic_v4.pth
  - motion_v4.cache.json / semantic_v4.cache.json (resumable 23-segment caches)
  - experiment_report.json

Does NOT modify configs/dual_v2.json, outputs/experiments/dual_v2/, or default weights.
Does NOT tune thresholds on the 23 historical regression videos.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import gc
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, cross_verify_motion, decide, fuse
from drone_rescue.inference.joint import JointScorer
from drone_rescue.temporal.normality import NormalSwimAnomalyModel, save_normality_checkpoint
from drone_rescue.temporal.tcn import WaterMotionStdKinTCN
from drone_rescue.temporal.video_clip import VIDEO_CLIP_DIM, VIDEO_CLIP_PROFILE, VIDEO_CLIP_WINDOW, VideoClipClassifier
from scripts.historical_holdouts import identity, protection
from scripts.run_dual import score as score_dual_predictions
from scripts.run_joint_video import read_manifest
from scripts.train_video_clip_head import load_blocked_groups

SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"
OUT = ROOT / "outputs/experiments/dual_v4"

MOTION_DET = ROOT / "outputs/experiments/joint_1216/yolo26m_v8_dual768_s2/detector/weights/best_o2m.pt"
SEM_DET = ROOT / "outputs/experiments/joint_1216/yolov8m_v8_reviewer/detector/weights/best.pt"
REVIEW_DET = ROOT.parent / "drone-rescue-detection/weights/pretrained/yolo11s.pt"
POSE_ONNX = ROOT / "weights/pretrained/yolo11n-pose.onnx"
VESSEL_DET = ROOT / "weights/pretrained/yolo26m.pt"

NOISY_NORMAL_SUBSTRS = (
    "whctvct",
    "ace-rabbit",
    "meningeal",
    "find-your-frequency",
    "experimental-studies",
    "health_check",
    "health check",
    "ride-the-wave",
    "deciphering",
    "zebrafish",
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def assign_balanced_folds(groups: list[str], y: np.ndarray, n_folds: int = 5) -> np.ndarray:
    """Greedily assign canonical groups to balance both positive count and total count."""
    grp_pos = Counter()
    grp_tot = Counter()
    for g, l in zip(groups, y.tolist()):
        grp_tot[g] += 1
        if l == 1:
            grp_pos[g] += 1

    fold_pos = [0] * n_folds
    fold_tot = [0] * n_folds
    grp_fold: dict[str, int] = {}
    for g in sorted(grp_tot, key=lambda k: (-grp_pos[k], -grp_tot[k], k)):
        f = min(range(n_folds), key=lambda i: (fold_pos[i], fold_tot[i]) if grp_pos[g] > 0 else (fold_tot[i], fold_pos[i]))
        grp_fold[g] = f
        fold_pos[f] += grp_pos[g]
        fold_tot[f] += grp_tot[g]
    return np.array([grp_fold[g] for g in groups], dtype=np.int64)


def fit_temperature_nll(logits: np.ndarray, y: np.ndarray, lo: float = 0.5, hi: float = 3.0) -> float:
    lt = torch.from_numpy(logits).float()
    yt = torch.from_numpy(y).long()
    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(lo, hi, 51):
        nll = float(F.cross_entropy(lt / float(t), yt).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def _roc_auc_np(y: np.ndarray, p: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).sum() + 0.5 * (diff == 0).sum()) / float(len(pos) * len(neg))


def binary_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    auc = _roc_auc_np(y, p)
    out: dict = {"roc_auc": round(auc, 4) if auc is not None else None}
    for thr in (0.50, 0.60, 0.80):
        pred = (p >= thr).astype(np.int64)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        rec = tp / max(tp + fn, 1)
        tnr = tn / max(tn + fp, 1)
        prec = tp / max(tp + fp, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        tag = f"thr_{int(round(thr * 100))}"
        out[tag] = {
            "balanced_accuracy": round(float(0.5 * (rec + tnr)), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "fpr": round(float(fp / max(fp + tn, 1)), 4),
        }
    return out


def train_motion_tcn(
    x_tr: torch.Tensor,
    m_tr: torch.Tensor,
    y_tr: torch.Tensor,
    f_tr: torch.Tensor,
    *,
    device: torch.device,
    seed: int = 42,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 2e-3,
) -> WaterMotionStdKinTCN:
    torch.manual_seed(seed)
    model = WaterMotionStdKinTCN(
        feature_dim=32, hidden_dim=64, layers=3, kernel_size=3, dropout=0.35, num_classes=2, dilations=(1, 2, 4)
    ).to(device)
    x_d, m_d, y_d, f_d = x_tr.to(device), m_tr.to(device), y_tr.to(device), f_tr.to(device)
    model.fit_feature_norm(x_d, m_d)

    n_pos = int((y_tr == 1).sum().item())
    n_neg = int((y_tr == 0).sum().item())
    pos_w = min(4.0, max(1.0, n_neg / max(n_pos, 1)))
    weight = torch.tensor([1.0, pos_w], device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = len(x_tr)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(device)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            wl, fl = model(x_d[idx], m_d[idx])
            loss_w = F.cross_entropy(wl, y_d[idx], weight=weight, label_smoothing=0.05)
            targets_f = f_d[idx].masked_fill(~m_d[idx], -100)
            loss_f = F.cross_entropy(fl.reshape(-1, 2), targets_f.reshape(-1), weight=weight, ignore_index=-100)
            loss = loss_w + 0.5 * loss_f
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def fit_semantic_head(x_tr: np.ndarray, y_tr: np.ndarray) -> VideoClipClassifier:
    """Fit L2-regularized binary linear head mapped cleanly into VideoClipClassifier (pure PyTorch)."""
    mu = x_tr.mean(axis=0).astype(np.float32)
    sd = np.maximum(x_tr.std(axis=0), 1e-4).astype(np.float32)
    z = torch.from_numpy(((x_tr - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    pos_w = torch.tensor(float(min(4.0, max(1.0, n_neg / max(n_pos, 1)))), dtype=torch.float32)

    torch.manual_seed(42)
    lin = torch.nn.Linear(VIDEO_CLIP_DIM, 1)
    torch.nn.init.zeros_(lin.weight)
    torch.nn.init.zeros_(lin.bias)
    opt = torch.optim.LBFGS(lin.parameters(), lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(lin(z).squeeze(-1), yt, pos_weight=pos_w) + 0.02 * (lin.weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)

    # Fold standardization back into raw 2048-d Linear weights
    w_raw = lin.weight.detach().numpy() / sd[None, :]
    b_raw = lin.bias.detach().numpy() - (w_raw @ mu)

    model = VideoClipClassifier(feature_dim=VIDEO_CLIP_DIM)
    with torch.no_grad():
        model.head.weight.copy_(torch.from_numpy(w_raw.astype(np.float32)))
        model.head.bias.copy_(torch.from_numpy(b_raw.astype(np.float32)))
    model.eval()
    return model


def build_purified_normal_manifold(tcn_data: dict, prot_groups: set[str], prot_shas: set[str]) -> dict:
    raw = torch.load(SUP / "round4/normal_manifold_windows.pt", map_location="cpu", weights_only=False)
    xs, wids, groups, pools, shas = [], [], [], [], []
    seen_wids: set[str] = set()
    dropped_noisy = 0

    for i, wid in enumerate(raw["window_ids"]):
        pool = raw["source_pools"][i]
        title_l = str(raw["titles"][i]).lower()
        # Only keep verified swimming public normal videos; drop off-topic hits
        if pool == "round4_public_normal":
            if any(bad in title_l for bad in NOISY_NORMAL_SUBSTRS):
                dropped_noisy += 1
                continue
        if pool.startswith("sup_v4_"):
            continue  # Re-add fresh R1-R4 y==0 negatives directly below
        if "under" in title_l and "malta" in str(raw["groups"][i]).lower():
            continue
        sha = raw["source_shas"][i].lower()
        grp = raw["groups"][i]
        if identity(grp) in prot_groups or sha in prot_shas:
            raise ValueError(f"Leakage detected in normal manifold: {grp}")
        if wid in seen_wids:
            continue
        seen_wids.add(wid)
        xs.append(raw["x"][i].float())
        wids.append(wid)
        groups.append(grp)
        pools.append(pool)
        shas.append(sha)

    # Add ALL R1-R4 confirmed y==0 Tier A & Tier B negatives
    for i, wid in enumerate(tcn_data["window_ids"]):
        if int(tcn_data["y"][i]) != 0:
            continue
        sha = tcn_data["source_shas"][i].lower()
        grp = tcn_data["groups"][i]
        if identity(grp) in prot_groups or sha in prot_shas:
            raise ValueError(f"Leakage detected in sup_v4 normal neg: {grp}")
        if wid in seen_wids:
            continue
        seen_wids.add(wid)
        xs.append(tcn_data["x"][i].float())
        wids.append(wid)
        groups.append(grp)
        pools.append(f"sup_v4_{tcn_data['tiers'][i]}_{tcn_data['roles'][i]}")
        shas.append(sha)

    return {
        "x": torch.stack(xs),
        "window_ids": wids,
        "groups": groups,
        "pools": pools,
        "shas": shas,
        "dropped_noisy_public": dropped_noisy,
    }


def extract_branch_cached(
    cache_path: Path,
    branch: str,
    items: list[dict],
    scorer_kwargs: dict,
    device: str = "cuda:0",
) -> dict:
    if cache_path.is_file():
        print(f"[cache hit] {cache_path}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))
    print(f"[extracting] {branch} on {len(items)} segments -> {cache_path.name}", flush=True)
    t0 = time.monotonic()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    model = JointScorer(**scorer_kwargs, device=device)
    model.context_only = True
    rows = []
    for i, row in enumerate(items):
        res = model.score_video(
            Path(row["video"]),
            start_frame=row["start_frame"],
            end_frame=row["end_frame"],
            sample_hz=10,
            max_age=14,
            batch_size=4,
            include_boxes=True,
        )
        rows.append(
            dict(
                video=row["video"],
                video_sha256=row["video_sha256"],
                start_frame=row["start_frame"],
                end_frame=row["end_frame"],
                fps=res["fps"],
                frame_count=res["frame_count"],
                evidence=res["evidence"],
            )
        )
        if (i + 1) % 5 == 0 or i + 1 == len(items):
            print(f"  [{branch}] {i+1}/{len(items)} done ({len(res['evidence'])} obs)", flush=True)
    payload = {
        "branch": branch,
        "seconds": round(time.monotonic() - t0, 2),
        "peak_bytes": int(torch.cuda.max_memory_allocated()) if device.startswith("cuda") else None,
        "rows": rows,
    }
    cache_path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    del model
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return payload


def eval_regression_combo(
    motion_rows: list[dict],
    sem_rows: list[dict],
    labels: list[dict],
    policy: DualPolicy,
    cv: CrossVerifyPolicy | None,
) -> tuple[dict, dict]:
    out_rows = []
    quad_counts = Counter()
    for a, b in zip(motion_rows, sem_rows, strict=True):
        meta = {k: a[k] for k in ("video_sha256", "start_frame", "end_frame", "fps", "frame_count")}
        left, right = a["evidence"], b["evidence"]
        m_res = decide(associate(left, []), meta["fps"], meta["frame_count"], policy, vessel_context=True, cross_verify=cv)
        s_res = decide(associate([], right), meta["fps"], meta["frame_count"], policy, semantic_internal=True, vessel_context=True)
        g_res = decide(associate(left, right), meta["fps"], meta["frame_count"], policy, vessel_context=True, cross_verify=cv)
        if cv is not None:
            for o in g_res["observations"]:
                quad_counts[o.get("cv_quadrant", "none")] += 1
        meta["motion_result"] = m_res
        meta["semantic_result"] = s_res
        meta["graded"] = g_res
        out_rows.append(meta)
    scores = score_dual_predictions({"rows": out_rows}, labels)
    return scores, dict(quad_counts)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Load & verify zero leakage
    prot = protection(ROOT / "outputs/joint", [])["blocked"]
    prot_groups = set(load_blocked_groups()) | set(prot["group"])
    diag_shas = {r["video_sha256"].lower() for r in read_jsonl(CAT / "val_video_diagnostic.jsonl") if r.get("video_sha256")}
    prot_shas = {h.lower() for h in prot["hash"]} | diag_shas

    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    assert tcn_data["window_ids"] == sem_data["window_ids"]

    for grp, sha in zip(tcn_data["groups"], tcn_data["source_shas"]):
        if identity(grp) in prot_groups or sha.lower() in prot_shas:
            raise ValueError(f"Leakage in supervised_v4: {grp}")

    manifold = build_purified_normal_manifold(tcn_data, prot_groups, prot_shas)
    print(
        f"Loaded R1-R4 aligned: N={len(tcn_data['y'])} (pos={int((tcn_data['y']==1).sum())}, neg={int((tcn_data['y']==0).sum())}), "
        f"purified normal manifold: N={len(manifold['x'])} (dropped_noisy_public={manifold['dropped_noisy_public']})",
        flush=True,
    )

    x_all = tcn_data["x"].float()
    m_all = tcn_data["mask"].bool()
    y_all = tcn_data["y"].long()
    f_all = tcn_data["frames"].long()
    x_sem_all = sem_data["X"].float().numpy()
    groups_all = list(tcn_data["groups"])
    roles_all = list(tcn_data["roles"])
    y_np = y_all.numpy()

    # 2. Strict 5-fold group-held-out OOF evaluation
    folds = assign_balanced_folds(groups_all, y_np, n_folds=5)
    n = len(y_np)
    oof_tcn_logits = np.zeros((n, 2), dtype=np.float32)
    oof_sem_logits = np.zeros((n, 2), dtype=np.float32)
    oof_anomaly = np.zeros(n, dtype=np.float32)
    oof_low_motion = np.zeros(n, dtype=bool)
    cv_policy = CrossVerifyPolicy()

    for k in range(5):
        va_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]
        va_groups = {groups_all[i] for i in va_idx}
        tr_groups = {groups_all[i] for i in tr_idx}
        assert va_groups.isdisjoint(tr_groups)

        # Motion TCN
        m_model = train_motion_tcn(
            x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], device=device, seed=42 + k
        )
        with torch.no_grad():
            wl, _ = m_model(x_all[va_idx].to(device), m_all[va_idx].to(device))
            oof_tcn_logits[va_idx] = wl.cpu().numpy()

        # Normality model (strictly excluding val-fold groups, zero positive labels!)
        man_keep = [i for i, g in enumerate(manifold["groups"]) if g not in va_groups]
        n_model = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=64, latent_dim=16, dilations=(1, 2))
        n_model.fit_normal_manifold(
            manifold["x"][man_keep], epochs=40, batch_size=64, lr=2e-3, seed=42 + k, device=device, center_quantile=0.85
        )
        s_out = n_model.score(x_all[va_idx].to(device), m_all[va_idx].to(device))
        oof_anomaly[va_idx] = s_out["anomaly"].cpu().numpy()
        oof_low_motion[va_idx] = s_out["low_motion"].cpu().numpy()

        # Semantic B branch
        s_model = fit_semantic_head(x_sem_all[tr_idx], y_np[tr_idx])
        with torch.no_grad():
            sl, _ = s_model(torch.from_numpy(x_sem_all[va_idx]).unsqueeze(1))
            oof_sem_logits[va_idx] = sl.numpy()
        print(f"  [OOF fold {k+1}/5] tr={len(tr_idx)} va={len(va_idx)} pos_va={int(y_np[va_idx].sum())} man_tr={len(man_keep)}", flush=True)

    t_motion = fit_temperature_nll(oof_tcn_logits, y_np)
    t_sem = fit_temperature_nll(oof_sem_logits, y_np)
    p_motion = torch.softmax(torch.from_numpy(oof_tcn_logits) / t_motion, dim=-1)[:, 1].numpy()
    p_sem = torch.softmax(torch.from_numpy(oof_sem_logits) / t_sem, dim=-1)[:, 1].numpy()
    p_motion_cv = np.array([
        cross_verify_motion(float(pm), float(sa), yellow=0.60, low_motion=bool(lm), cv=cv_policy)["effective_risk"]
        for pm, sa, lm in zip(p_motion, oof_anomaly, oof_low_motion)
    ], dtype=np.float32)
    p_joint_no_cv = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(p_motion, p_sem)], dtype=np.float32)
    p_joint_cv = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(p_motion_cv, p_sem)], dtype=np.float32)

    role_anom = {}
    for role_name in sorted(set(roles_all)):
        vals = oof_anomaly[[i for i, r in enumerate(roles_all) if r == role_name]]
        role_anom[role_name] = {
            "count": int(len(vals)),
            "mean": round(float(vals.mean()), 4),
            "median": round(float(np.median(vals)), 4),
        }

    oof_report = {
        "n_windows": n,
        "n_positive": int((y_np == 1).sum()),
        "n_negative": int((y_np == 0).sum()),
        "temperatures": {"motion_tcn": t_motion, "semantic": t_sem},
        "motion_tcn_only": binary_metrics(y_np, p_motion),
        "motion_plus_normality_cv": binary_metrics(y_np, p_motion_cv),
        "semantic_only": binary_metrics(y_np, p_sem),
        "joint_no_cv": binary_metrics(y_np, p_joint_no_cv),
        "joint_with_cv": binary_metrics(y_np, p_joint_cv),
        "anomaly_standalone_roc_auc": round(float(_roc_auc_np(y_np, oof_anomaly) or 0.0), 4),
        "anomaly_by_role": role_anom,
    }
    print("OOF summary:", json.dumps(oof_report, ensure_ascii=False, indent=2), flush=True)

    # 3. Train & save full clean V4 checkpoints
    all_groups = sorted(set(groups_all))
    full_motion = train_motion_tcn(x_all, m_all, y_all, f_all, device=device, seed=42)
    m_state = {k: v.detach().cpu() for k, v in full_motion.state_dict().items()}
    for branch_name, out_p in (("surface", OUT / "motion_tcn_v4_surface.pth"), ("aerial", OUT / "motion_tcn_v4_aerial.pth")):
        ckpt = {
            "state_dict": m_state,
            "feature_profile": "local_flow_v1",
            "feature_dim": 32,
            "hidden_dim": 64,
            "layers": 3,
            "kernel_size": 3,
            "dropout": 0.35,
            "num_classes": 2,
            "dilations": [1, 2, 4],
            "window": 16,
            "min_length": 3,
            "motion_transform": "relative_water_kin_std",
            "temperature": t_motion,
            "branch": branch_name,
            "ensemble_size": 1,
            "member_sha256": [],
            "training_groups": all_groups,
            "diagnostic_only": True,
        }
        torch.save(ckpt, out_p)

    full_norm = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=64, latent_dim=16, dilations=(1, 2))
    norm_stats = full_norm.fit_normal_manifold(
        manifold["x"], epochs=40, batch_size=64, lr=2e-3, seed=42, device=device, center_quantile=0.85
    )
    save_normality_checkpoint(
        full_norm,
        OUT / "normality_v4.pth",
        meta={
            "num_windows": len(manifold["x"]),
            "unique_groups": len(set(manifold["groups"])),
            "by_pool": dict(Counter(manifold["pools"])),
            "dropped_noisy_public": manifold["dropped_noisy_public"],
            "fit_stats": norm_stats,
        },
    )

    full_sem = fit_semantic_head(x_sem_all, y_np)
    s_ckpt = {
        "state_dict": {k: v.detach().cpu() for k, v in full_sem.state_dict().items()},
        "feature_profile": VIDEO_CLIP_PROFILE,
        "feature_dim": VIDEO_CLIP_DIM,
        "window": VIDEO_CLIP_WINDOW,
        "min_length": 3,
        "dilations": (1,),
        "motion_transform": VIDEO_CLIP_PROFILE,
        "temperature": t_sem,
        "branch": "surface",
        "ensemble_size": 1,
        "member_sha256": [],
        "training_groups": all_groups,
        "diagnostic_only": True,
    }
    torch.save(s_ckpt, OUT / "semantic_v4.pth")
    del full_motion, full_norm, full_sem
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    # 4. End-to-end 23-segment historical regression (fixed default policies, NO tuning!)
    manifest_rows = read_manifest(ROOT / "outputs/joint/maritime-waterborne-rescue-diagnostic.json", graded=True)
    items = [
        dict(video=str(r["video"]), video_sha256=r["video_sha256"], start_frame=r.get("start_frame", 0), end_frame=r.get("end_frame"))
        for r in manifest_rows
    ]
    labels = [
        dict(
            video_sha256=r["video_sha256"],
            start_frame=r.get("start_frame", 0),
            end_frame=r.get("end_frame"),
            events=r["events"],
            event_targets=r.get("event_targets", []),
            group=r["group"],
        )
        for r in manifest_rows
    ]

    dev_str = str(device)
    m_cache = extract_branch_cached(
        OUT / "motion_v4.cache.json",
        "motion_v4",
        items,
        dict(
            detector_weights=MOTION_DET,
            temporal_weights=OUT / "motion_tcn_v4_surface.pth",
            aerial_weights=OUT / "motion_tcn_v4_aerial.pth",
            normality_weights=OUT / "normality_v4.pth",
            review_weights=REVIEW_DET,
            pose_weights=POSE_ONNX,
            vessel_weights=VESSEL_DET,
            confidence=0.18,
            tracking_confidence=0.06,
            cooperative=True,
            imgsz=640,
            tiled=True,
            tile_grid=2,
            review_scale=3,
            temporal_weight=0.85,
        ),
        device=dev_str,
    )
    # Enable context_only parity inside cached extraction? JointScorer defaults context_only=False;
    # run exact regression scoring with default DualPolicy & CrossVerifyPolicy.
    s_cache = extract_branch_cached(
        OUT / "semantic_v4.cache.json",
        "semantic_v4",
        items,
        dict(
            detector_weights=SEM_DET,
            temporal_weights=OUT / "semantic_v4.pth",
            confidence=0.18,
            tracking_confidence=0.06,
            cooperative=True,
            imgsz=640,
            tiled=True,
            tile_grid=2,
        ),
        device=dev_str,
    )

    policy = DualPolicy()
    scores_no_cv, _ = eval_regression_combo(m_cache["rows"], s_cache["rows"], labels, policy, cv=None)
    scores_with_cv, quad_counts = eval_regression_combo(m_cache["rows"], s_cache["rows"], labels, policy, cv=cv_policy)

    dual_v2_report = json.loads((ROOT / "outputs/experiments/dual_v2/report.json").read_text(encoding="utf-8"))
    report = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnostic_only": True,
        "thresholds_tuned_on_regression": False,
        "policy": asdict(policy),
        "cross_verify_policy": asdict(cv_policy),
        "dataset": {
            "aligned_windows": n,
            "positive_windows": int((y_np == 1).sum()),
            "negative_windows": int((y_np == 0).sum()),
            "unique_groups": len(all_groups),
            "normal_manifold_windows": len(manifold["x"]),
            "normal_manifold_groups": len(set(manifold["groups"])),
            "normal_manifold_by_pool": dict(Counter(manifold["pools"])),
            "dropped_noisy_public_normal": manifold["dropped_noisy_public"],
        },
        "oof_5fold": oof_report,
        "regression_23seg": {
            "dual_v2_baseline": dual_v2_report["overall"],
            "v4_no_cv": scores_no_cv,
            "v4_with_cv": scores_with_cv,
            "cv_quadrant_counts": quad_counts,
        },
        "runtime": {
            "motion_seconds": m_cache["seconds"],
            "motion_peak_bytes": m_cache["peak_bytes"],
            "semantic_seconds": s_cache["seconds"],
            "semantic_peak_bytes": s_cache["peak_bytes"],
        },
    }
    (OUT / "experiment_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report["regression_23seg"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
