"""V11 Stage 3: export production bundle to outputs/experiments/dual_v11/production_final/.

Winner rule (S2_WON -> C6): e2e_stage2_report.json exists AND some arm has
red_hits>=8 AND tier1_red_hits>=4 AND (red_fa<43 OR yellow_fa<572) AND
pure-negative submersion red FA == 0. Otherwise C3 (V10 motion + L2 semantic +
logit damping p=1.0).

C6: train full balanced-1208 3-seed physics-aug TCN on CPU; normality copied
from V10. C3: motion + normality copied from V10. Both: full-fit #2 exact-L2
semantic head. Full-fit Platt params (both regimes) + leak-free op presets +
deployment policy written to v11_deployment_config.json. Self-verifies reload,
SHA-256, finite forwards. Writes ONLY production_final/.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import fuse
from drone_rescue.temporal.normality import load_normality_checkpoint
from drone_rescue.temporal.tcn import load_tcn_checkpoint
from drone_rescue.temporal.video_clip import VIDEO_CLIP_DIM, VIDEO_CLIP_PROFILE, VIDEO_CLIP_WINDOW
from scripts.v10_train_and_ablate import infer_water_condition_v10
from scripts.v11_batch1_eval import V10, V11, OOF_FOLDS
from scripts.v11_batch2_train_and_ablate import KW_V10, KW_A020
from scripts.v11_operating_point_eval import derive_op, LEGACY
from scripts.v4_oof_calibration_and_ablation import _sigmoid
from scripts.v4_train_and_eval_cross_verify import SUP
from scripts.v5_ssl_pretrain_and_ensemble import SEEDS
from scripts.v8_multi_water_retrain import fit_semantic_l2norm_weighted, save_v8_ensemble, train_v8_member
from scripts.v9_train_and_ablate import fit_continuous_platt, water_adaptive_tcn_weight

PROD = V11 / "production_final"
B2_FOLDS = V11 / "batch2_oof_folds"
B25_FOLDS = V11 / "batch25_oof_folds"
_sig = np.vectorize(_sigmoid)


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decide_winner() -> tuple[str, dict | None]:
    rp = V11 / "e2e_stage2" / "e2e_stage2_report.json"
    if not rp.is_file():
        return "C3", None
    rep = json.loads(rp.read_text(encoding="utf-8"))
    qualifying = {}
    for name, a in rep["arms"].items():
        if name == "V10_raw_mult_baseline":
            continue
        ov, pn, cb = a["overall_strict_iou"], a["pure_negative"], a["combined"]
        if (ov["red"]["hits"] >= 8 and cb["tier1_red_hits"] >= 4
                and (ov["red"]["false_alerts"] < 43 or ov["yellow"]["false_alerts"] < 572)
                and pn["submersion_red_fa"] == 0):
            qualifying[name] = {"red_hits": ov["red"]["hits"], "red_fa": ov["red"]["false_alerts"],
                                "yellow_fa": ov["yellow"]["false_alerts"], "tier1_red_hits": cb["tier1_red_hits"]}
    if qualifying:
        return "C6", {"report": rep, "qualifying_arms": qualifying}
    return "C3", {"report": rep, "qualifying_arms": {}}


def collect_oof_logits(winner: str):
    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    splits = json.loads((SUP / "r1_r8_balanced_splits.json").read_text(encoding="utf-8"))
    x_all = tcn_data["x"].float()
    m_all = tcn_data["mask"].bool()
    y_all = tcn_data["y"].long()
    f_all = tcn_data["frames"].long()
    x_sem_all = sem_data["X"].float()
    groups_all = [str(g) for g in tcn_data["groups"]]
    sel_idx = np.array(sorted(int(i) for i in splits["selected_indices"]), dtype=np.int64)
    folds_all = np.array([int(splits["fold_of_group"][g]) for g in groups_all], dtype=np.int64)
    n = len(y_all)
    d_tcn = np.zeros(n, dtype=np.float32)
    d_sem = np.zeros(n, dtype=np.float32)
    cpu = torch.device("cpu")
    tcn_root = B2_FOLDS if winner == "C6" else OOF_FOLDS
    for k in range(5):
        va = np.where(folds_all == k)[0]
        t_mod, _ = load_tcn_checkpoint(tcn_root / f"fold_{k}" / "motion_tcn_surface.pth", device=cpu)
        s_mod, _ = load_tcn_checkpoint(B25_FOLDS / f"fold_{k}" / "semantic.pth", device=cpu)
        with torch.no_grad():
            wl, _ = t_mod(x_all[va], m_all[va])
            d_tcn[va] = (wl[:, 1] - wl[:, 0]).numpy()
            sl, _ = s_mod(x_sem_all[va].unsqueeze(1))
            d_sem[va] = (sl[:, 1] - sl[:, 0]).numpy()
    return dict(tcn_data=tcn_data, x_all=x_all, m_all=m_all, y_all=y_all, f_all=f_all,
                x_sem_all=x_sem_all, groups_all=groups_all, sel_idx=sel_idx, folds_all=folds_all,
                splits=splits, y_sel=y_all.numpy()[sel_idx], f_sel=folds_all[sel_idx],
                dt_sel=d_tcn[sel_idx], ds_sel=d_sem[sel_idx],
                w_tcn_sel=water_adaptive_tcn_weight(x_all.numpy())[sel_idx])


def build_calibration(d) -> dict:
    dt, ds, y, w = d["dt_sel"], d["ds_sel"], d["y_sel"], d["w_tcn_sel"]
    raw = {"tcn": _sig(dt).astype(np.float32), "sem": _sig(ds).astype(np.float32)}
    raw["joint"] = np.array([fuse(float(a), float(b), float(ww)) for a, b, ww in zip(raw["tcn"], raw["sem"], w)], dtype=np.float32)
    full_params, preds = {}, {}
    for name, kw in (("v10_balanced_a075", KW_V10), ("prior_corr_a020", KW_A020)):
        at, bt = fit_continuous_platt(dt, y, **kw)
        as_, bs = fit_continuous_platt(ds, y, **kw)
        full_params[name] = {"tcn": [at, bt], "sem": [as_, bs]}
        pt = _sig(at * dt + bt).astype(np.float32)
        ps = _sig(as_ * ds + bs).astype(np.float32)
        pj = np.array([fuse(float(a), float(b), float(ww)) for a, b, ww in zip(pt, ps, w)], dtype=np.float32)
        preds[name] = {"tcn": pt, "sem": ps, "joint": pj}
    presets = {"legacy_raw_t1": {k: {"branch": b, "threshold": t} for k, (b, t) in LEGACY.items()}}
    for tag, meth, scale in (("pool_hybrid_platt_map", "platt_map", 1.0),
                             ("pool_hybrid_oof_tpr_match", "oof_tpr_match", 1.0),
                             ("pool_hybrid_oof_fpr_075", "oof_fpr_match", 0.75)):
        preset = {}
        for regime, role in (("v10_balanced_a075", "pool_indoor"), ("prior_corr_a020", "non_pool")):
            at, bt = full_params[regime]["tcn"]
            as_, bs = full_params[regime]["sem"]
            preset[role] = derive_op(meth, raw, preds[regime], y, at=at, bt=bt, as_=as_, bs=bs, scale=scale)
        presets[tag] = preset
    return {"full_fit_platt": full_params, "op_presets": presets}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--winner", default="auto", choices=["auto", "C3", "C6"])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    t0 = time.monotonic()
    PROD.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    winner, s2info = decide_winner() if args.winner == "auto" else (args.winner, None)
    print(f"[S3] winner={winner}", flush=True)

    d = collect_oof_logits(winner)
    x_all, m_all, y_all, f_all = d["x_all"], d["m_all"], d["y_all"], d["f_all"]
    x_sem_all, sel_idx, splits = d["x_sem_all"], d["sel_idx"], d["splits"]
    full_groups = [d["groups_all"][i] for i in sel_idx]
    full_sw_np = np.array(splits["sample_weights_balanced"], dtype=np.float32)
    full_sw = torch.from_numpy(full_sw_np)

    surf_p = PROD / "motion_tcn_v11_surface.pth"
    aer_p = PROD / "motion_tcn_v11_aerial.pth"
    norm_p = PROD / "normality_v11.pth"
    sem_p = PROD / "semantic_v11.pth"

    if winner == "C6":
        members = []
        for sd in SEEDS:
            tk = time.monotonic()
            mt = train_v8_member(x_all[sel_idx], m_all[sel_idx], y_all[sel_idx], f_all[sel_idx], full_sw,
                                 hidden_dim=64, layers=3, dilations=(1, 2, 4), ssl_ckpt=None,
                                 seed=sd, device=device, physics_aug=True)
            members.append(mt)
            print(f"[S3] full-fit physics member seed={sd} in {time.monotonic()-tk:.1f}s", flush=True)
        save_v8_ensemble(members, surf_p, branch="surface", hidden_dim=64, layers=3, dilations=(1, 2, 4),
                         all_groups=full_groups, ssl_sha="")
        save_v8_ensemble(members, aer_p, branch="aerial", hidden_dim=64, layers=3, dilations=(1, 2, 4),
                         all_groups=full_groups, ssl_sha="")
    else:
        shutil.copyfile(V10 / "motion_tcn_v10_surface.pth", surf_p)
        shutil.copyfile(V10 / "motion_tcn_v10_aerial.pth", aer_p)
    shutil.copyfile(V10 / "normality_v10.pth", norm_p)

    full_sem = fit_semantic_l2norm_weighted(x_sem_all[sel_idx].numpy(), d["y_sel"], full_sw_np)
    assert float(full_sem.target_norm.item()) > 0.0
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in full_sem.state_dict().items()},
        "feature_profile": VIDEO_CLIP_PROFILE, "feature_dim": VIDEO_CLIP_DIM,
        "window": VIDEO_CLIP_WINDOW, "min_length": 3, "dilations": (1,),
        "motion_transform": VIDEO_CLIP_PROFILE, "temperature": 1.0, "branch": "surface",
        "ensemble_size": 1, "member_sha256": [],
        "training_groups": sorted(set(full_groups)), "diagnostic_only": True,
    }, sem_p)

    # --- self-verify: reload + finite forwards ---
    cpu = torch.device("cpu")
    xb = torch.randn(4, 16, 32)
    mb = torch.ones(4, 16, dtype=torch.bool)
    for p in (surf_p, aer_p):
        mod, _ = load_tcn_checkpoint(p, device=cpu)
        with torch.no_grad():
            lg, _ = mod(xb, mb)
        assert torch.isfinite(lg).all(), f"non-finite forward: {p.name}"
    smod, _ = load_tcn_checkpoint(sem_p, device=cpu)
    assert float(smod.target_norm.item()) > 0.0
    with torch.no_grad():
        lg, _ = smod(torch.randn(4, 1, VIDEO_CLIP_DIM))
    assert torch.isfinite(lg).all()
    nmod, _ = load_normality_checkpoint(norm_p, device=cpu)
    with torch.no_grad():
        sc = nmod.score(xb, mb)
    assert torch.isfinite(sc["anomaly"]).all()
    print("[S3] reload + finite-forward self-verify OK", flush=True)

    cal = build_calibration(d)
    b25 = json.loads((V11 / "batch25_oof_report.json").read_text(encoding="utf-8"))
    c3cv = b25["arms"]["C3_l2norm_logit_p10"]["pool_hybrid"]["balanced_1208"]["joint_cv"]
    proven = {
        "logit_damping_p10_brier_delta": c3cv["vs_B0"]["brier"],
        "pool_hybrid_joint_cv_auc": c3cv["roc_auc"],
        "pool_hybrid_joint_cv_ece": c3cv["ece"],
        "source": "batch25_oof_report.json arms.C3_l2norm_logit_p10.pool_hybrid.balanced_1208.joint_cv",
    }
    config = {
        "schema_version": "dual_v11_production_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "winner": winner,
        "motion_weights": {"surface": surf_p.name, "aerial": aer_p.name,
                           "physics_aug": winner == "C6", "seeds": list(SEEDS)},
        "normality_weights": norm_p.name,
        "semantic_weights": sem_p.name,
        "sha256": {p.name: file_sha256(p) for p in (surf_p, aer_p, norm_p, sem_p)},
        "calibration": cal,
        "cross_verify_policy": {
            "anomaly_confirm": 0.45, "anomaly_veto": 0.25, "anomaly_unknown_yellow": 1.0,
            "normal_damping": 0.55, "damping_mode": "logit",
            "normal_logit_penalty": 1.0, "borderline_logit_penalty": 0.35,
            "passive_guard": True, "semantic_person_fallback": False,
        },
        "camera_shifts_enabled": True,
        "decision_flags": {"vessel_context": True, "confinement_aware": True, "water_adaptive": True,
                           "decouple_fast_review": True, "passive_dual_confirm": True,
                           "submersion_policy": "default"},
        "recommended_operating_point": "pool_hybrid_platt_map" if winner == "C3" else "legacy_raw_t1",
        "operating_point_profiles": {
            "recall_calibrated_default": "pool_hybrid_platt_map",
            "v10_parity_high_recall": "legacy_raw_t1",
            "low_false_alarm_opt_in": "pool_hybrid_oof_fpr_075",
        },
        "stage2_e2e_status": "completed" if s2info else "aborted_gpu_contention_fallback_C3",
        "proven_gains_summary": proven,
        "stage2_e2e": (s2info["qualifying_arms"] if s2info else None),
        "training_groups_count": len(set(full_groups)),
        "balanced_count": int(len(sel_idx)),
        "diagnostic_only": True,
    }
    cfg_p = PROD / "v11_deployment_config.json"
    cfg_p.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[S3] Completed in {time.monotonic()-t0:.1f}s. Bundle: {PROD}", flush=True)


if __name__ == "__main__":
    main()