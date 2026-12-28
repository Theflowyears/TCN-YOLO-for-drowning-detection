"""V11 Batch 2.5: #2 exact-L2 semantic head + #17 manifold pseudo-negatives +
clean V10 logit-damping ablation + fast E7 frozen-cache replay.
Writes ONLY outputs/experiments/dual_v11/batch25_oof_{folds,report.json}.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.evaluation.graded import measure
from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, cross_verify_motion, decide, fuse
from drone_rescue.inference.submersion import SubmersionPolicy
from drone_rescue.temporal.confinement import enrich_evidence_with_confinement
from drone_rescue.temporal.normality import load_normality_checkpoint
from drone_rescue.temporal.tcn import load_tcn_checkpoint
from drone_rescue.temporal.video_clip import VIDEO_CLIP_DIM, VIDEO_CLIP_PROFILE, VIDEO_CLIP_WINDOW
from drone_rescue.training.group_balance import compute_group_weights
from scripts.historical_holdouts import protection
from scripts.train_video_clip_head import load_blocked_groups
from scripts.v10_train_and_ablate import infer_water_condition_v10
from scripts.v11_batch1_eval import _boot_pair, V10, V11, OOF_FOLDS, CACHE_DIR
from scripts.v11_batch2_train_and_ablate import _auc_np, _boot_auc, _nested_platt, _metrics, KW_V10, KW_A020
from scripts.v4_oof_calibration_and_ablation import _sigmoid, recalibrate_evidence
from scripts.v4_train_and_eval_cross_verify import CAT, SUP, binary_metrics, build_purified_normal_manifold, read_jsonl
from scripts.v5_ssl_pretrain_and_ensemble import SEEDS
from scripts.v8_multi_water_retrain import fit_semantic_l2norm_weighted, save_v8_ensemble, train_v8_member
from scripts.v9_train_and_ablate import fit_continuous_platt, water_adaptive_tcn_weight
from scripts.v10_eval_synergy_and_submersion_fix import _split_submersion

B25 = V11 / "batch25_oof_folds"
B2_FOLDS = V11 / "batch2_oof_folds"
_sig = np.vectorize(_sigmoid)


def select_pseudo_negatives(manifold, va_groups, va_shas, tr_wids):
    """Disjoint high-confidence SSL normal candidates (index list)."""
    cand = []
    for i, pool in enumerate(manifold["pools"]):
        if str(pool).startswith("sup_v4_"):
            continue
        if manifold["groups"][i] in va_groups:
            continue
        if str(manifold["shas"][i]).lower() in va_shas:
            continue
        if manifold["window_ids"][i] in tr_wids:
            continue
        cand.append(i)
    return cand


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    t0 = time.monotonic()
    B25.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    print(f"[B2.5] device={device}", flush=True)

    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    splits = json.loads((SUP / "r1_r8_balanced_splits.json").read_text(encoding="utf-8"))
    prot = protection(ROOT / "outputs/joint", [])["blocked"]
    prot_groups = set(load_blocked_groups()) | set(prot["group"])
    diag_shas = {r["video_sha256"].lower() for r in read_jsonl(CAT / "val_video_diagnostic.jsonl") if r.get("video_sha256")}
    prot_shas = {h.lower() for h in prot["hash"]} | diag_shas
    manifold = build_purified_normal_manifold(tcn_data, prot_groups, prot_shas)

    x_all = tcn_data["x"].float()
    m_all = tcn_data["mask"].bool()
    y_all = tcn_data["y"].long()
    f_all = tcn_data["frames"].long()
    x_sem_all = sem_data["X"].float()
    groups_all = [str(g) for g in tcn_data["groups"]]
    views_all = [str(v) for v in tcn_data["views"]]
    water_all = [infer_water_condition_v10(g, v) for g, v in zip(groups_all, views_all)]
    shas_all = [str(s).lower() for s in tcn_data["source_shas"]]
    wids_all = [str(w) for w in tcn_data["window_ids"]]
    y_np = y_all.numpy()
    n = len(y_np)
    sel_idx = np.array(sorted(int(i) for i in splits["selected_indices"]), dtype=np.int64)
    folds_all = np.array([int(splits["fold_of_group"][g]) for g in groups_all], dtype=np.int64)
    y_sel = y_np[sel_idx]
    f_sel = folds_all[sel_idx]
    g_sel = [groups_all[i] for i in sel_idx]
    w_sel = [water_all[i] for i in sel_idx]
    is_pool_sel = np.array([w == "pool_indoor" for w in w_sel])
    w_tcn_sel = water_adaptive_tcn_weight(x_all.numpy())[sel_idx]
    r78_sel = np.array([g.startswith(("user_batch_r7:", "user_normal_r8:")) for g in g_sel])

    # frozen V10 + Stage1 B1 logits
    d_tcn_v10 = np.zeros(n, dtype=np.float32)
    d_sem_v10 = np.zeros(n, dtype=np.float32)
    d_tcn_b1 = np.zeros(n, dtype=np.float32)
    d_sem_l2 = np.zeros(n, dtype=np.float32)
    d_pneg025 = np.zeros(n, dtype=np.float32)
    d_pneg050 = np.zeros(n, dtype=np.float32)
    anom_v10 = np.zeros(n, dtype=np.float32)
    lowm_v10 = np.zeros(n, dtype=bool)
    pneg_stats = []
    for k in range(5):
        tk = time.monotonic()
        va_idx = np.where(folds_all == k)[0]
        tr_idx = np.array([i for i in sel_idx if folds_all[i] != k], dtype=np.int64)
        va_groups = {groups_all[i] for i in va_idx}
        va_shas = {shas_all[i] for i in va_idx}
        tr_wids = {wids_all[i] for i in tr_idx}
        tr_groups = [groups_all[i] for i in tr_idx]
        tr_sw_np = np.array(compute_group_weights(tr_groups, mode="inv_sqrt", max_weight=4.0), dtype=np.float32)
        tr_sw = torch.from_numpy(tr_sw_np)
        fdir = OOF_FOLDS / f"fold_{k}"
        bdir = B25 / f"fold_{k}"
        bdir.mkdir(parents=True, exist_ok=True)

        t_mod, _ = load_tcn_checkpoint(fdir / "motion_tcn_surface.pth", device=device)
        s_mod0, _ = load_tcn_checkpoint(fdir / "semantic.pth", device=device)
        n_mod, _ = load_normality_checkpoint(fdir / "normality.pth", device=device)
        b1_mod, _ = load_tcn_checkpoint(B2_FOLDS / f"fold_{k}" / "motion_tcn_surface.pth", device=device)
        with torch.no_grad():
            wl, _ = t_mod(x_all[va_idx].to(device), m_all[va_idx].to(device))
            d_tcn_v10[va_idx] = (wl[:, 1] - wl[:, 0]).cpu().numpy()
            sl, _ = s_mod0(x_sem_all[va_idx].unsqueeze(1).to(device))
            d_sem_v10[va_idx] = (sl[:, 1] - sl[:, 0]).cpu().numpy()
            wl, _ = b1_mod(x_all[va_idx].to(device), m_all[va_idx].to(device))
            d_tcn_b1[va_idx] = (wl[:, 1] - wl[:, 0]).cpu().numpy()
            sc = n_mod.score(x_all[va_idx].to(device), m_all[va_idx].to(device))
            anom_v10[va_idx] = sc["anomaly"].cpu().numpy()
            lowm_v10[va_idx] = sc["low_motion"].cpu().numpy()

        # --- #2 exact-L2 semantic head ---
        s_mod = fit_semantic_l2norm_weighted(x_sem_all[tr_idx].numpy(), y_np[tr_idx], tr_sw_np)
        assert float(s_mod.target_norm.item()) > 0.0
        torch.save({
            "state_dict": {kk: v.detach().cpu() for kk, v in s_mod.state_dict().items()},
            "feature_profile": VIDEO_CLIP_PROFILE, "feature_dim": VIDEO_CLIP_DIM,
            "window": VIDEO_CLIP_WINDOW, "min_length": 3, "dilations": (1,),
            "motion_transform": VIDEO_CLIP_PROFILE, "temperature": 1.0, "branch": "surface",
            "ensemble_size": 1, "member_sha256": [],
            "training_groups": sorted(set(tr_groups)), "diagnostic_only": True,
        }, bdir / "semantic.pth")
        s_rl, _ = load_tcn_checkpoint(bdir / "semantic.pth", device=device)
        assert float(s_rl.target_norm.item()) > 0.0
        with torch.no_grad():
            sl, _ = s_rl(x_sem_all[va_idx].unsqueeze(1).to(device))
            d_sem_l2[va_idx] = (sl[:, 1] - sl[:, 0]).cpu().numpy()

        # --- #17 pseudo-negatives ---
        cand = select_pseudo_negatives(manifold, va_groups, va_shas, tr_wids)
        x_cand = manifold["x"][cand]
        m_cand = torch.ones((len(cand), 16), dtype=torch.bool)
        with torch.no_grad():
            scc = n_mod.score(x_cand.to(device), m_cand.to(device))
        anom_c = scc["anomaly"].cpu().numpy()
        active = ~scc["low_motion"].cpu().numpy()
        if active.sum() >= 10:
            thr = float(np.quantile(anom_c[active], 0.50))
            keep = [cand[i] for i in range(len(cand)) if active[i] and anom_c[i] <= thr]
        else:
            thr = float(np.quantile(anom_c, 0.50))
            keep = [cand[i] for i in range(len(cand)) if anom_c[i] <= thr]
        keep = keep[:400]
        assert len(keep) > 0, f"fold {k}: no pseudo-negatives"
        pn_groups = [manifold["groups"][i] for i in keep]
        pneg_stats.append({"fold": k, "n_cand": len(cand), "n_pneg": len(keep),
                           "pneg_groups_count": len(set(pn_groups))})
        x_pn = manifold["x"][keep]
        m_pn = torch.ones((len(keep), 16), dtype=torch.bool)
        y_pn = torch.zeros(len(keep), dtype=torch.long)
        f_pn = torch.zeros((len(keep), 16), dtype=torch.long)
        sw_pn_base = np.array(compute_group_weights(pn_groups, mode="inv_sqrt", max_weight=4.0), dtype=np.float32)
        for pw, d_out in ((0.25, d_pneg025), (0.50, d_pneg050)):
            members = []
            x_tr2 = torch.cat([x_all[tr_idx], x_pn])
            m_tr2 = torch.cat([m_all[tr_idx], m_pn])
            y_tr2 = torch.cat([y_all[tr_idx], y_pn])
            f_tr2 = torch.cat([f_all[tr_idx], f_pn])
            sw2 = torch.from_numpy(np.concatenate([tr_sw_np, sw_pn_base * pw]))
            lt = []
            for sd in SEEDS:
                mt = train_v8_member(x_tr2, m_tr2, y_tr2, f_tr2, sw2,
                                     hidden_dim=64, layers=3, dilations=(1, 2, 4), ssl_ckpt=None,
                                     seed=sd + k, device=device, physics_aug=False)
                members.append(mt)
                with torch.no_grad():
                    wl, _ = mt(x_all[va_idx].to(device), m_all[va_idx].to(device))
                    lt.append((wl[:, 1] - wl[:, 0]).cpu().numpy())
            d_out[va_idx] = np.mean(lt, axis=0)
            tag = f"pneg{int(pw*100):03d}"
            save_v8_ensemble(members, bdir / f"motion_tcn_{tag}.pth", branch="surface",
                             hidden_dim=64, layers=3, dilations=(1, 2, 4),
                             all_groups=sorted(set(tr_groups + pn_groups)), ssl_sha="")
        print(f"[B2.5] fold {k} done in {time.monotonic()-tk:.1f}s (pneg={len(keep)}/{len(cand)})", flush=True)

    auc_t = _auc_np(y_sel, _sig(d_tcn_v10[sel_idx]))
    auc_s = _auc_np(y_sel, _sig(d_sem_v10[sel_idx]))
    assert abs(auc_t - 0.7821) < 1e-3 and abs(auc_s - 0.9004) < 1e-3, f"B0 parity failed {auc_t} {auc_s}"
    print(f"[B2.5] B0 parity OK: tcn={auc_t:.4f} sem={auc_s:.4f}", flush=True)

    cv_mult = CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
                                normal_damping=0.55, passive_guard=True, semantic_person_fallback=False)
    def cv_logit(pen):
        return CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
                                 normal_damping=0.55, passive_guard=True, semantic_person_fallback=False,
                                 damping_mode="logit", normal_logit_penalty=pen, borderline_logit_penalty=0.35)

    arms_spec = {
        "B0_v10_ref":               dict(tcn=d_tcn_v10,  sem=d_sem_v10, cv=cv_mult),
        "C1_sem_l2norm":            dict(tcn=d_tcn_v10,  sem=d_sem_l2,  cv=cv_mult),
        "C2_v10_logit_p10":         dict(tcn=d_tcn_v10,  sem=d_sem_v10, cv=cv_logit(1.0)),
        "C2_v10_logit_p15":         dict(tcn=d_tcn_v10,  sem=d_sem_v10, cv=cv_logit(1.5)),
        "C3_l2norm_logit_p10":      dict(tcn=d_tcn_v10,  sem=d_sem_l2,  cv=cv_logit(1.0)),
        "C3_l2norm_logit_p15":      dict(tcn=d_tcn_v10,  sem=d_sem_l2,  cv=cv_logit(1.5)),
        "C4_pneg025":               dict(tcn=d_pneg025,  sem=d_sem_l2,  cv=cv_mult),
        "C4_pneg050":               dict(tcn=d_pneg050,  sem=d_sem_l2,  cv=cv_mult),
        "C5_pneg025_logit_p10":     dict(tcn=d_pneg025,  sem=d_sem_l2,  cv=cv_logit(1.0)),
        "C5_pneg050_logit_p10":     dict(tcn=d_pneg050,  sem=d_sem_l2,  cv=cv_logit(1.0)),
        "C6_b1phys_l2norm_logit_p10": dict(tcn=d_tcn_b1, sem=d_sem_l2,  cv=cv_logit(1.0)),
    }
    results = {}
    nested_dump = {}
    subsets = {"balanced_1208": np.ones(len(y_sel), dtype=bool)}
    for cond in sorted(set(w_sel)):
        subsets[cond] = np.array([w == cond for w in w_sel])
    subsets["r7_r8_hardneg"] = r78_sel
    for arm, spec in arms_spec.items():
        dt = spec["tcn"][sel_idx]
        ds = spec["sem"][sel_idx]
        anom = anom_v10[sel_idx]
        lowm = lowm_v10[sel_idx]
        cv = spec["cv"]
        arm_res = {}
        for cal_name, hybrid in (("v10_balanced", False), ("pool_hybrid", True)):
            pt, ps, params = _nested_platt(dt, ds, y_sel, f_sel, is_pool_sel, hybrid=hybrid)
            nested_dump[f"{arm}|{cal_name}"] = params
            pcv = np.array([cross_verify_motion(
                float(p), float(sa), yellow=0.60, low_motion=bool(lm), cv=cv)["effective_risk"]
                for p, sa, lm in zip(pt, anom, lowm)], dtype=np.float32)
            pj = np.array([fuse(float(a), float(b), float(w)) for a, b, w in zip(pt, ps, w_tcn_sel)], dtype=np.float32)
            pjcv = np.array([fuse(float(a), float(b), float(w)) for a, b, w in zip(pcv, ps, w_tcn_sel)], dtype=np.float32)
            branches = {"tcn": pt, "sem": ps, "joint": pj, "joint_cv": pjcv}
            cal_res = {}
            for sub, mask in subsets.items():
                yy = y_sel[mask]
                gg = [g for g, mm in zip(g_sel, mask) if mm]
                sub_res = {}
                for bname, pp in branches.items():
                    pm = pp[mask]
                    if yy.min() == yy.max():
                        sub_res[bname] = {"n": int(mask.sum()), "pos": int(yy.sum()),
                                          "mean_p": round(float(pm.mean()), 4),
                                          "fpr_50": round(float((pm >= 0.5).mean()), 4)}
                        continue
                    met = _metrics(yy, pm)
                    if arm != "B0_v10_ref" and len(yy) > 10:
                        b0 = results["B0_v10_ref"][cal_name][sub][bname]
                        met["vs_B0"] = _boot_pair(yy, b0["_p"], pm, gg)
                        met["auc_vs_B0"] = _boot_auc(yy, b0["_p"], pm, gg)
                    met["_p"] = pm
                    sub_res[bname] = met
                cal_res[sub] = sub_res
            arm_res[cal_name] = cal_res
        results[arm] = arm_res
        b = arm_res["pool_hybrid"]["balanced_1208"]
        print(f"[B2.5] {arm:28s} tcn={b['tcn']['roc_auc']:.4f} sem={b['sem']['roc_auc']:.4f} "
              f"joint={b['joint']['roc_auc']:.4f} cv={b['joint_cv']['roc_auc']:.4f} cvECE={b['joint_cv']['ece']:.4f}", flush=True)

    # --- fast E7 frozen-cache replay (#13 + calibration ops) ---
    from scripts.v10_eval_r6_r8_long_videos import build_video_specs
    from scripts.v11_operating_point_eval import derive_op, _policy_and_floors, POOL_STEMS
    specs = build_video_specs()
    m_raw = {s["stem"]: json.loads((CACHE_DIR / f"{s['stem']}_motion.json").read_text(encoding="utf-8")) for s in specs}
    s_raw = {s["stem"]: json.loads((CACHE_DIR / f"{s['stem']}_semantic.json").read_text(encoding="utf-8")) for s in specs}
    cam_data = json.loads((V11 / "r6_r8_camera_shifts.json").read_text(encoding="utf-8"))
    cam_by_sha = {sha: {int(kk): tuple(vv) for kk, vv in d.items()} for sha, d in cam_data["shifts"].items()}
    m_conf = {kk: enrich_evidence_with_confinement([v])[0] for kk, v in m_raw.items()}
    sp_policy = SubmersionPolicy()

    # leak-free per-fold platt for V10 logits (pool_hybrid)
    dt_sel = d_tcn_v10[sel_idx]
    ds_sel = d_sem_v10[sel_idx]
    raw_sel = {"tcn": _sig(dt_sel).astype(np.float32), "sem": _sig(ds_sel).astype(np.float32)}
    raw_sel["joint"] = np.array([fuse(float(a), float(b), float(w)) for a, b, w in zip(raw_sel["tcn"], raw_sel["sem"], w_tcn_sel)], dtype=np.float32)
    preds_reg, nested_reg = {}, {}
    for name, kw in (("v10_balanced_a075", KW_V10), ("prior_corr_a020", KW_A020)):
        pt = np.zeros_like(dt_sel); ps = np.zeros_like(ds_sel)
        plist = []
        for k in range(5):
            tr = f_sel != k; va = f_sel == k
            at, bt = fit_continuous_platt(dt_sel[tr], y_sel[tr], **kw)
            as_, bs = fit_continuous_platt(ds_sel[tr], y_sel[tr], **kw)
            plist.append([at, bt, as_, bs])
            pt[va] = _sig(at * dt_sel[va] + bt).astype(np.float32)
            ps[va] = _sig(as_ * ds_sel[va] + bs).astype(np.float32)
        pj = np.array([fuse(float(a), float(b), float(w)) for a, b, w in zip(pt, ps, w_tcn_sel)], dtype=np.float32)
        preds_reg[name] = {"tcn": pt, "sem": ps, "joint": pj}
        nested_reg[name] = plist
    methods = [("platt_map", 1.0), ("oof_tpr_match", 1.0), ("oof_fpr_match", 1.0), ("oof_fpr_match", 0.75)]
    ops_nested = {}
    for reg in preds_reg:
        for meth, scale in methods:
            per_fold = []
            for k in range(5):
                tr = f_sel != k
                at, bt, as_, bs = nested_reg[reg][k]
                raw_tr = {b: arr[tr] for b, arr in raw_sel.items()}
                cal_tr = {b: arr[tr] for b, arr in preds_reg[reg].items()}
                per_fold.append(derive_op(meth, raw_tr, cal_tr, y_sel[tr], at=at, bt=bt, as_=as_, bs=bs, scale=scale))
            ops_nested[(reg, meth, scale)] = per_fold

    import math as _math
    def _run_arm(reg=None, op_key=None, *, cam_subm=False, pool_hybrid=False, cv=None):
        cv = cv or cv_mult
        rows_std = []
        subm_neg_y = subm_neg_r = 0
        comb_tot = comb_y = comb_r = t1_tot = t1_r = 0
        y_lats, r_lats = [], []
        for sp in specs:
            stem = sp["stem"]; k = sp["fold"]
            use_reg = reg
            if pool_hybrid:
                use_reg = "v10_balanced_a075" if stem in POOL_STEMS else "prior_corr_a020"
            if use_reg:
                at, bt, as_, bs = nested_reg[use_reg][k]
                md0 = recalibrate_evidence([m_raw[stem]], t_old=1.0, a_new=at, b_new=bt, is_motion=True)[0]
                sd0 = recalibrate_evidence([s_raw[stem]], t_old=1.0, a_new=as_, b_new=bs, is_motion=False)[0]
                md = enrich_evidence_with_confinement([md0])[0]
            else:
                md, sd0 = m_conf[stem], s_raw[stem]
            if op_key:
                meth, scale = op_key
                pol, floors = _policy_and_floors(ops_nested[(use_reg, meth, scale)][k])
            else:
                pol, floors = DualPolicy(), {}
            cam_map = cam_by_sha.get(sp["video_sha256"], {}) if cam_subm else None
            res = decide(associate(md["evidence"], sd0["evidence"]), float(md["fps"]), int(md["frame_count"]), pol,
                         vessel_context=True, cross_verify=cv, confinement_aware=True,
                         submersion=sp_policy, water_adaptive=True,
                         decouple_fast_review=True, passive_dual_confirm=True,
                         camera_shifts=cam_map, **floors)
            fps, fc = float(md["fps"]), int(md["frame_count"])
            clean_graded, subm_events = _split_submersion(res)
            row = {"video_sha256": sp["video_sha256"], "start_frame": sp["start_frame"], "end_frame": sp["end_frame"],
                   "fps": fps, "frame_count": fc, "events": sp["events"], "event_targets": sp["event_targets"],
                   "group": sp["source_group"], "tier": sp["tier"], "is_pure_negative": sp["is_pure_negative"],
                   "graded": clean_graded}
            rows_std.append(row)
            v_my, v_mr = measure([row], "yellow"), measure([row], "red")
            v_sy = sum(1 for e in subm_events if e["level"] == "yellow")
            v_sr = sum(1 for e in subm_events if e["level"] == "red")
            if sp["is_pure_negative"]:
                subm_neg_y += v_sy; subm_neg_r += v_sr
            for ei, em in enumerate(sp["event_meta"]):
                sf, ef = em["start_frame"], em["end_frame"]
                lcx, lcy = em["last_centroid"]
                win_end = min(fc, ef + int(round(35.0 * fps)))
                hy, hr = ei in v_my["matched_indices"], ei in v_mr["matched_indices"]
                hy_lat = round(float(v_my["matched_indices"][ei]), 2) if hy else None
                hr_lat = round(float(v_mr["matched_indices"][ei]), 2) if hr else None
                for se in subm_events:
                    if not (sf <= se["frame"] <= win_end):
                        continue
                    pp = se.get("projected_point")
                    if pp and _math.hypot(float(pp[0]) - lcx, float(pp[1]) - lcy) <= 0.15:
                        if se["level"] == "yellow" and not hy:
                            hy = True
                            hy_lat = hy_lat if hy_lat is not None else round((se["frame"] - sf) / fps, 2)
                        if se["level"] == "red" and not hr:
                            hr = True
                            hr_lat = hr_lat if hr_lat is not None else round((se["frame"] - sf) / fps, 2)
                comb_tot += 1; comb_y += int(hy); comb_r += int(hr)
                if hy and hy_lat is not None: y_lats.append(hy_lat)
                if hr and hr_lat is not None: r_lats.append(hr_lat)
                if sp["tier"] == "double_unseen":
                    t1_tot += 1; t1_r += int(hr)
        t1_rows = [r for r in rows_std if r["tier"] == "double_unseen"]
        neg_rows = [r for r in rows_std if r["is_pure_negative"]]
        from scripts.v4_oof_calibration_and_ablation import compact_branch
        return {
            "overall_strict_iou": compact_branch({"yellow": measure(rows_std, "yellow"), "red": measure(rows_std, "red")}),
            "tier1_strict_iou": compact_branch({"yellow": measure(t1_rows, "yellow"), "red": measure(t1_rows, "red")}),
            "pure_negative": {"yellow_fa": measure(neg_rows, "yellow")["false_alerts"],
                              "red_fa": measure(neg_rows, "red")["false_alerts"],
                              "submersion_yellow_fa": subm_neg_y, "submersion_red_fa": subm_neg_r},
            "combined": {"events": comb_tot, "yellow_hits": comb_y, "red_hits": comb_r, "tier1_red_hits": t1_r,
                         "median_yellow_latency_s": round(float(statistics.median(y_lats)), 2) if y_lats else None,
                         "median_red_latency_s": round(float(statistics.median(r_lats)), 2) if r_lats else None},
        }

    e7 = {"V10_raw_mult": _run_arm(cam_subm=False)}
    ov = e7["V10_raw_mult"]["overall_strict_iou"]
    assert (ov["yellow"]["hits"], ov["yellow"]["false_alerts"], ov["red"]["hits"], ov["red"]["false_alerts"]) == (11, 572, 8, 43), f"E7 parity failed: {ov}"
    assert e7["V10_raw_mult"]["tier1_strict_iou"]["red"]["hits"] == 4
    print("[B2.5] E7 baseline parity OK", flush=True)
    e7["V10_raw_logit_p10"] = _run_arm(cam_subm=True, cv=cv_logit(1.0))
    e7["V10_raw_logit_p15"] = _run_arm(cam_subm=True, cv=cv_logit(1.5))
    e7["hyb_old_thr_mult"] = _run_arm(None, cam_subm=True, pool_hybrid=True)
    e7["hyb_old_thr_logit_p10"] = _run_arm(None, cam_subm=True, pool_hybrid=True, cv=cv_logit(1.0))
    e7["hyb_platt_map_mult"] = _run_arm(None, ("platt_map", 1.0), cam_subm=True, pool_hybrid=True)
    e7["hyb_platt_map_logit_p10"] = _run_arm(None, ("platt_map", 1.0), cam_subm=True, pool_hybrid=True, cv=cv_logit(1.0))
    e7["hyb_tpr_mult"] = _run_arm(None, ("oof_tpr_match", 1.0), cam_subm=True, pool_hybrid=True)
    e7["hyb_tpr_logit_p10"] = _run_arm(None, ("oof_tpr_match", 1.0), cam_subm=True, pool_hybrid=True, cv=cv_logit(1.0))
    e7["hyb_fpr100_logit_p10"] = _run_arm(None, ("oof_fpr_match", 1.0), cam_subm=True, pool_hybrid=True, cv=cv_logit(1.0))
    e7["hyb_fpr075_logit_p10"] = _run_arm(None, ("oof_fpr_match", 0.75), cam_subm=True, pool_hybrid=True, cv=cv_logit(1.0))

    def _strip(obj):
        if isinstance(obj, dict):
            return {kk: _strip(vv) for kk, vv in obj.items() if kk != "_p"}
        return obj
    report = {
        "schema_version": "dual_v11_batch25_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.monotonic() - t0, 2),
        "b0_parity": {"tcn_auc": auc_t, "sem_auc": auc_s},
        "pneg_stats": pneg_stats,
        "arms": _strip(results),
        "nested_platt_params": nested_dump,
        "e7_frozen_cache_replay": e7,
    }
    out_p = V11 / "batch25_oof_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[B2.5] Completed in {report['runtime_seconds']}s. Saved: {out_p}", flush=True)


if __name__ == "__main__":
    main()