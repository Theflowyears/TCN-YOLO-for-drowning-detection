"""Fast, leak-free OOF Calibration & S_anomaly Ablation on cached V4 regression observations.

Strictly ZERO threshold tuning on the 23 historical regression videos:
  - All probability calibrations (C_prev_unweighted, C0_raw_T1, C1_balanced_platt, C2_balanced_temp)
    are fitted strictly on 5-fold group-held-out OOF logits from R1-R4 data.
  - Exact q95 anomaly recentering is fitted strictly on the purified normal manifold (y == 0).
  - Replays exact TrackGate / TemporalPriorityGate / SignalGate on cached evidence
    and asserts parity max_abs_diff < 5e-4 against C_prev_unweighted before reporting.

Writes strictly to outputs/experiments/dual_v4/ablation_report.json.
Does NOT modify configs/dual_v2.json or any default weights.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.cooperation import SignalGate, make_track_gate, pose_adjusted_risk
from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, cross_verify_motion, decide, fuse
from drone_rescue.temporal.normality import NormalSwimAnomalyModel, load_normality_checkpoint
from scripts.historical_holdouts import identity, protection
from scripts.run_dual import score as score_dual_predictions
from scripts.run_joint_video import read_manifest
from scripts.train_video_clip_head import load_blocked_groups
from scripts.v4_train_and_eval_cross_verify import (
    CAT,
    OUT,
    SUP,
    assign_balanced_folds,
    binary_metrics,
    build_purified_normal_manifold,
    fit_semantic_head,
    read_jsonl,
    train_motion_tcn,
)


def _clamp_logit(p: float, eps: float = 1e-6) -> float:
    pc = max(eps, min(1.0 - eps, float(p)))
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 40.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -40.0))
    return z / (1.0 + z)


def fit_balanced_temp(d: np.ndarray, y: np.ndarray, t_lo: float = 0.5, t_hi: float = 2.0) -> tuple[float, float]:
    dt = torch.from_numpy(d).float()
    yt = torch.from_numpy(y).float()
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    pw = torch.tensor(float(n_neg / n_pos), dtype=torch.float32)
    best_t, best_loss = 1.0, float("inf")
    for t in np.linspace(t_lo, t_hi, 61):
        loss = float(F.binary_cross_entropy_with_logits(dt / float(t), yt, pos_weight=pw).item())
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    return round(1.0 / best_t, 5), 0.0


def fit_balanced_platt(d: np.ndarray, y: np.ndarray, a_lo: float = 0.5, a_hi: float = 2.5) -> tuple[float, float]:
    dt = torch.from_numpy(d).float()
    yt = torch.from_numpy(y).float()
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    pw = torch.tensor(float(n_neg / n_pos), dtype=torch.float32)
    best_a, best_b, best_loss = 1.0, 0.0, float("inf")
    for a in np.linspace(a_lo, a_hi, 21):
        for b in np.linspace(-2.0, 2.0, 81):
            loss = float(F.binary_cross_entropy_with_logits(float(a) * dt + float(b), yt, pos_weight=pw).item())
            if loss < best_loss:
                best_loss = loss
                best_a, best_b = float(a), float(b)
    return round(best_a, 5), round(best_b, 5)


def recalibrate_evidence(
    rows: list[dict],
    *,
    t_old: float,
    a_new: float,
    b_new: float,
    is_motion: bool,
    anom_center_old: float = 0.0,
    anom_center_new: float | None = None,
    anom_scale: float = 1.0,
) -> list[dict]:
    out_rows = []
    tw = 0.85 if is_motion else None
    for row in rows:
        gates = {}
        signals = {}
        new_ev = []
        for obs in row["evidence"]:
            d_win = t_old * _clamp_logit(obs["window"])
            d_lat = t_old * _clamp_logit(obs["latest"])
            p_win = _sigmoid(a_new * d_win + b_new)
            p_lat = _sigmoid(a_new * d_lat + b_new)
            tid = obs["track"]
            if tid not in gates:
                gates[tid] = make_track_gate(0.18, tw)
            verified_arg = obs["verified"] if is_motion else None
            dec = gates[tid].update(obs["time"], obs["box"], obs["confidence"], p_win, p_lat, verified=verified_arg)
            risk = dec.risk
            if is_motion:
                if tid not in signals:
                    signals[tid] = SignalGate()
                risk = pose_adjusted_risk(signals[tid], obs["time"], obs["raised"], dec, tw)
            e = dict(obs)
            e["window"] = p_win
            e["latest"] = p_lat
            e["action"] = max(0.0, dec.action)
            e["risk"] = risk
            e["reliability"] = dec.reliability
            e["reason"] = dec.reason
            if is_motion and anom_center_new is not None and obs.get("anomaly") is not None:
                raw = anom_center_old + anom_scale * _clamp_logit(obs["anomaly"])
                e["anomaly"] = _sigmoid((raw - anom_center_new) / max(anom_scale, 0.5))
            new_ev.append(e)
        nr = dict(row)
        nr["evidence"] = new_ev
        out_rows.append(nr)
    return out_rows


def check_parity(orig_rows: list[dict], replay_rows: list[dict]) -> float:
    max_diff = 0.0
    for a, b in zip(orig_rows, replay_rows, strict=True):
        for oa, ob in zip(a["evidence"], b["evidence"], strict=True):
            max_diff = max(max_diff, abs(oa["action"] - ob["action"]), abs(oa["risk"] - ob["risk"]))
    return max_diff


def compact_branch(res: dict) -> dict:
    return {
        lvl: {
            "hits": res[lvl]["hits"],
            "events": res[lvl]["events"],
            "recall": round(float(res[lvl]["recall"] or 0.0), 4),
            "false_alerts": res[lvl]["false_alerts"],
            "false_per_minute": round(float(res[lvl]["false_per_minute"]), 3),
            "wrong_target": res[lvl].get("wrong_target", 0),
            "outside": res[lvl].get("outside", 0),
            "duplicate": res[lvl].get("duplicate", 0),
        }
        for lvl in ("yellow", "red")
    }


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    prot = protection(ROOT / "outputs/joint", [])["blocked"]
    prot_groups = set(load_blocked_groups()) | set(prot["group"])
    diag_shas = {r["video_sha256"].lower() for r in read_jsonl(CAT / "val_video_diagnostic.jsonl") if r.get("video_sha256")}
    prot_shas = {h.lower() for h in prot["hash"]} | diag_shas

    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    manifold = build_purified_normal_manifold(tcn_data, prot_groups, prot_shas)

    x_all = tcn_data["x"].float()
    m_all = tcn_data["mask"].bool()
    y_all = tcn_data["y"].long()
    f_all = tcn_data["frames"].long()
    x_sem_all = sem_data["X"].float().numpy()
    groups_all = list(tcn_data["groups"])
    y_np = y_all.numpy()

    # 1. Exact 5-fold group-OOF raw logit diffs & q85/q95 anomaly scores
    folds = assign_balanced_folds(groups_all, y_np, n_folds=5)
    n = len(y_np)
    d_motion_oof = np.zeros(n, dtype=np.float32)
    d_sem_oof = np.zeros(n, dtype=np.float32)
    anom_q85_oof = np.zeros(n, dtype=np.float32)
    anom_q95_oof = np.zeros(n, dtype=np.float32)
    low_m_oof = np.zeros(n, dtype=bool)

    print("Recomputing exact 5-fold group-OOF raw logits and q85/q95 anomaly...", flush=True)
    for k in range(5):
        va_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]
        va_groups = {groups_all[i] for i in va_idx}

        m_model = train_motion_tcn(x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], device=device, seed=42 + k)
        with torch.no_grad():
            wl, _ = m_model(x_all[va_idx].to(device), m_all[va_idx].to(device))
            d_motion_oof[va_idx] = (wl[:, 1] - wl[:, 0]).cpu().numpy()

        man_keep = [i for i, g in enumerate(manifold["groups"]) if g not in va_groups]
        n_model = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=64, latent_dim=16, dilations=(1, 2))
        n_model.fit_normal_manifold(
            manifold["x"][man_keep], epochs=40, batch_size=64, lr=2e-3, seed=42 + k, device=device, center_quantile=0.85
        )
        s85 = n_model.score(x_all[va_idx].to(device), m_all[va_idx].to(device))
        anom_q85_oof[va_idx] = s85["anomaly"].cpu().numpy()
        low_m_oof[va_idx] = s85["low_motion"].cpu().numpy()

        # Exact q95 recenter on fold-k normal manifold only (zero val leakage, zero pos labels)
        s_tr_raw = n_model.score(manifold["x"][man_keep].to(device))["raw_score"]
        c95 = float(torch.quantile(s_tr_raw, 0.95).item())
        c85 = float(n_model.score_center.item())
        sc = float(n_model.score_scale.item())
        for idx_i, a_old in zip(va_idx, anom_q85_oof[va_idx], strict=True):
            raw = c85 + sc * _clamp_logit(a_old)
            anom_q95_oof[idx_i] = _sigmoid((raw - c95) / max(sc, 0.5))

        s_model = fit_semantic_head(x_sem_all[tr_idx], y_np[tr_idx])
        with torch.no_grad():
            sl, _ = s_model(torch.from_numpy(x_sem_all[va_idx]).unsqueeze(1))
            d_sem_oof[va_idx] = (sl[:, 1] - sl[:, 0]).numpy()

    # Exact full normality_v4.pth q85 -> q95 recenter parameters
    full_norm, _ = load_normality_checkpoint(OUT / "normality_v4.pth", device=device)
    full_c85 = float(full_norm.score_center.item())
    full_scale = float(full_norm.score_scale.item())
    full_raw = full_norm.score(manifold["x"].to(device))["raw_score"]
    full_c95 = float(torch.quantile(full_raw, 0.95).item())

    # 2. Fit OOF-only probability calibrations
    t_old_m, t_old_s = 1.75, 2.50
    calibrations = {
        "C_prev_unweighted": {"motion": (round(1.0 / t_old_m, 5), 0.0), "semantic": (round(1.0 / t_old_s, 5), 0.0)},
        "C0_raw_T1": {"motion": (1.0, 0.0), "semantic": (1.0, 0.0)},
        "C1_balanced_platt": {"motion": fit_balanced_platt(d_motion_oof, y_np), "semantic": fit_balanced_platt(d_sem_oof, y_np)},
        "C2_balanced_temp": {"motion": fit_balanced_temp(d_motion_oof, y_np), "semantic": fit_balanced_temp(d_sem_oof, y_np)},
    }
    print("Calibrations (OOF-only):", json.dumps(calibrations, indent=2), flush=True)

    # 3. Load cached 23-segment regression observations & run parity self-check
    m_orig = json.loads((OUT / "motion_v4.cache.json").read_text(encoding="utf-8"))["rows"]
    s_orig = json.loads((OUT / "semantic_v4.cache.json").read_text(encoding="utf-8"))["rows"]
    m_par = recalibrate_evidence(m_orig, t_old=t_old_m, a_new=1.0 / t_old_m, b_new=0.0, is_motion=True)
    s_par = recalibrate_evidence(s_orig, t_old=t_old_s, a_new=1.0 / t_old_s, b_new=0.0, is_motion=False)
    diff_m = check_parity(m_orig, m_par)
    diff_s = check_parity(s_orig, s_par)
    print(f"Parity check max_abs_diff: motion={diff_m:.2e}, semantic={diff_s:.2e}", flush=True)
    if max(diff_m, diff_s) >= 5e-4:
        raise RuntimeError(f"Parity check failed: motion={diff_m}, semantic={diff_s}")

    manifest_rows = read_manifest(ROOT / "outputs/joint/maritime-waterborne-rescue-diagnostic.json", graded=True)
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

    # 4. Pre-registered S_anomaly ablation arms
    arms = {
        "A0_no_cv": {"use_q95": False, "cv": None},
        "A1_veto_only": {
            "use_q95": False,
            "cv": CrossVerifyPolicy(anomaly_confirm=0.55, anomaly_veto=0.35, anomaly_unknown_yellow=1.0, normal_damping=0.55, passive_guard=True),
        },
        "A2_soft_veto_only": {
            "use_q95": False,
            "cv": CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.30, anomaly_unknown_yellow=1.0, normal_damping=0.60, passive_guard=True),
        },
        "A3_q95_strict_unknown": {
            "use_q95": True,
            "cv": CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=0.95, normal_damping=0.55, passive_guard=True),
        },
        "A4_prev_default_cv": {
            "use_q95": False,
            "cv": CrossVerifyPolicy(),
        },
    }

    policy = DualPolicy()
    results = {}
    for c_name, c_cfg in calibrations.items():
        am, bm = c_cfg["motion"]
        as_, bs = c_cfg["semantic"]
        pm_oof = np.array([_sigmoid(am * d + bm) for d in d_motion_oof], dtype=np.float32)
        ps_oof = np.array([_sigmoid(as_ * d + bs) for d in d_sem_oof], dtype=np.float32)

        m_reg_85 = recalibrate_evidence(m_orig, t_old=t_old_m, a_new=am, b_new=bm, is_motion=True)
        m_reg_95 = recalibrate_evidence(
            m_orig, t_old=t_old_m, a_new=am, b_new=bm, is_motion=True,
            anom_center_old=full_c85, anom_center_new=full_c95, anom_scale=full_scale,
        )
        s_reg = recalibrate_evidence(s_orig, t_old=t_old_s, a_new=as_, b_new=bs, is_motion=False)

        arm_results = {}
        for a_name, a_cfg in arms.items():
            cv = a_cfg["cv"]
            use_q95 = a_cfg["use_q95"]
            anom_oof = anom_q95_oof if use_q95 else anom_q85_oof

            pm_cv_oof = np.array([
                cross_verify_motion(float(pm), float(sa), yellow=0.60, low_motion=bool(lm), cv=cv)["effective_risk"]
                for pm, sa, lm in zip(pm_oof, anom_oof, low_m_oof)
            ], dtype=np.float32)
            pj_oof = np.array([fuse(float(a), float(b), 0.70) for a, b in zip(pm_cv_oof, ps_oof)], dtype=np.float32)

            m_rows = m_reg_95 if use_q95 else m_reg_85
            eval_rows = []
            quad_counts = Counter()
            for a, b in zip(m_rows, s_reg, strict=True):
                meta = {k: a[k] for k in ("video_sha256", "start_frame", "end_frame", "fps", "frame_count")}
                m_res = decide(associate(a["evidence"], []), meta["fps"], meta["frame_count"], policy, vessel_context=True, cross_verify=cv)
                s_res = decide(associate([], b["evidence"]), meta["fps"], meta["frame_count"], policy, semantic_internal=True, vessel_context=True)
                g_res = decide(associate(a["evidence"], b["evidence"]), meta["fps"], meta["frame_count"], policy, vessel_context=True, cross_verify=cv)
                if cv is not None:
                    for o in g_res["observations"]:
                        quad_counts[o.get("cv_quadrant", "none")] += 1
                meta["motion_result"] = m_res
                meta["semantic_result"] = s_res
                meta["graded"] = g_res
                eval_rows.append(meta)

            reg_scores = score_dual_predictions({"rows": eval_rows}, labels)
            arm_results[a_name] = {
                "oof_motion_cv": binary_metrics(y_np, pm_cv_oof),
                "oof_joint_cv": binary_metrics(y_np, pj_oof),
                "regression_motion": compact_branch(reg_scores["motion_result"]),
                "regression_semantic": compact_branch(reg_scores["semantic_result"]),
                "regression_graded": compact_branch(reg_scores["graded"]),
                "cv_quadrant_counts": dict(quad_counts),
            }
        results[c_name] = arm_results

    dual_v2_rep = json.loads((ROOT / "outputs/experiments/dual_v2/report.json").read_text(encoding="utf-8"))
    report = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "parity_max_abs_diff": {"motion": diff_m, "semantic": diff_s},
        "normality_recenter": {"score_center_q85": round(full_c85, 5), "score_center_q95": round(full_c95, 5), "score_scale": round(full_scale, 5)},
        "calibrations_oof_only": calibrations,
        "dual_v2_baseline": compact_branch(dual_v2_rep["overall"]["graded"]),
        "results": results,
    }
    (OUT / "ablation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    print("\n=== 23-SEGMENT REGRESSION GRADED SUMMARY (fixed DualPolicy, NO tuning on regression) ===")
    bv2 = report["dual_v2_baseline"]
    print(f"{'dual_v2_baseline':44s} | Y {bv2['yellow']['hits']}/9 FA={bv2['yellow']['false_alerts']:3d} ({bv2['yellow']['false_per_minute']:5.2f}/m) | R {bv2['red']['hits']}/9 FA={bv2['red']['false_alerts']:2d} ({bv2['red']['false_per_minute']:4.2f}/m)")
    for c_name, arms_d in results.items():
        for a_name, r in arms_d.items():
            g = r["regression_graded"]
            sup_cnt = r["cv_quadrant_counts"].get("normal_swim_suppressed", 0)
            unk_cnt = r["cv_quadrant_counts"].get("unknown_anomaly_review", 0)
            print(
                f"{c_name + ' / ' + a_name:44s} | "
                f"Y {g['yellow']['hits']}/9 FA={g['yellow']['false_alerts']:3d} ({g['yellow']['false_per_minute']:5.2f}/m) | "
                f"R {g['red']['hits']}/9 FA={g['red']['false_alerts']:2d} ({g['red']['false_per_minute']:4.2f}/m) | "
                f"sup={sup_cnt:4d} unk={unk_cnt:4d}"
            )


if __name__ == "__main__":
    main()
