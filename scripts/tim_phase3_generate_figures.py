"""Generate 7 publication-grade 300-DPI IEEE TIM vector figures (PDF + PNG) strictly from on-disk JSONs.

Academic de-jargonized revision (zero internal tags like Idea #1/#2, V8..V10, R1..R8, E0..E7, ud_04).
Fixes Fig. 6 to plot single GT-matched victim / primary real-swimmer tracks (eliminating max-across-tracks clutter).
Adds Fig. 7: IEEE TIM Calibration Metrology, Wave-Clutter Uncertainty & Cascaded Duty-Cycle Efficiency.
NO raw video frames or identifiable accident-victim faces anywhere.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.inference.dual import CrossVerifyPolicy, DualPolicy, associate, decide
from drone_rescue.inference.submersion import SubmersionPolicy
from drone_rescue.temporal.confinement import enrich_evidence_with_confinement
from scripts.v10_eval_r6_r8_long_videos import build_video_specs

OUT = ROOT / "paper_tim/figures"
EX = ROOT / "outputs/experiments"
V10 = EX / "dual_v10"
TIM = V10 / "tim_paper"
CACHE = V10 / "r6_r8_e2e/caches"

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#5C6370"
C_DARK = "#1F2937"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.8,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.06, dpi=300)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.06, dpi=300)
    plt.close(fig)
    print(f"  [fig] saved {name}.{{pdf,png}}", flush=True)


def fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.75))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#F4F6F9", ec=C_DARK, lw=0.85, title_c=C_DARK, tfs=5.7, sfs=4.6):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=lw)
        ax.add_patch(p)
        if sub:
            lines = sub.count("\n") + 1
            ty = y + h * (0.68 if lines >= 2 else 0.65)
            sy = y + h * (0.29 if lines >= 2 else 0.30)
            ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color=title_c)
            ax.text(x + w / 2, sy, sub, ha="center", va="center", fontsize=sfs, color="#374151", linespacing=1.18)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color=title_c)

    def arrow(x1, y1, x2, y2, c=C_DARK, ls="-", lw=0.9):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7.5, lw=lw, linestyle=ls, color=c))

    # Branch bands
    ax.add_patch(FancyBboxPatch((13.5, 23.0), 63.2, 18.8, boxstyle="round,pad=0.25,rounding_size=1.2", fc="#EFF6FF", ec=C_BLUE, lw=0.7, ls="--", alpha=0.8))
    ax.text(14.8, 40.6, "Branch A: Motion-Kinematic Primary (0.257M / 0.0075 GFLOPs)", fontsize=5.1, fontweight="bold", color=C_BLUE, va="top")

    ax.add_patch(FancyBboxPatch((13.5, 2.8), 63.2, 16.4, boxstyle="round,pad=0.25,rounding_size=1.2", fc="#FFF7ED", ec=C_RED, lw=0.7, ls="--", alpha=0.8))
    ax.text(14.8, 18.0, "Branch B: Semantic Verification (No Solo Red)", fontsize=5.3, fontweight="bold", color=C_RED, va="top")

    # Input
    box(0.8, 17.0, 10.6, 10.0, "Video\nStream", "10 Hz clock\nShared frames", fc="#E5E7EB", ec=C_DARK, tfs=5.8, sfs=4.6)

    # Branch A
    box(15.0, 26.2, 14.5, 11.2, "YOLO26m\nWiSE-FT", "Tiled det. + MOT\nYOLO11s ROI ver.", fc="#FFFFFF", ec=C_BLUE, tfs=5.7, sfs=4.5)
    box(32.0, 31.8, 18.8, 6.2, "32-d Motion + Flow", r"$u_{\mathrm{wave}}$ / $u_{\mathrm{exc}}$", fc="#FFFFFF", ec=C_BLUE, tfs=5.4, sfs=4.6)
    box(32.0, 24.4, 18.8, 6.0, "MHCA Confinement", "4/6/8 s + 0.8 s guard", fc="#FFFFFF", ec=C_GREEN, title_c=C_GREEN, tfs=5.2, sfs=4.5)
    box(53.4, 31.8, 21.8, 6.2, "3-Seed Causal TCN", r"$d\in\{1,2,4\}$, dual-view", fc="#DBEAFE", ec=C_BLUE, tfs=5.4, sfs=4.6)
    box(53.4, 24.4, 21.8, 6.0, "Normality Autoenc.", r"$S_{\mathrm{anom}}$ + low-motion", fc="#DCFCE7", ec=C_GREEN, title_c="#065F46", tfs=5.2, sfs=4.5)

    # Branch B
    box(15.0, 4.8, 14.5, 10.6, "Shared / Indep.\nDetector*", "Cascaded YOLO26m\nor indep. YOLOv8m", fc="#FFFFFF", ec=C_RED, tfs=5.3, sfs=4.3)
    box(32.0, 4.8, 21.2, 10.6, "Multi-Scale 3D\nEncoder", "Swin3D-T (2.2x, 1.65x)\n+ R(2+1)D-18 (2048-d)", fc="#FFFFFF", ec=C_RED, tfs=5.5, sfs=4.5)
    box(55.8, 4.8, 19.4, 10.6, "L2-Norm Linear\nSemantic Head", "Group-weighted\nPlatt calibrated", fc="#FFEDD5", ec=C_RED, tfs=5.4, sfs=4.5)

    # Right columns
    box(79.6, 24.4, 18.2, 13.4, "Wave-SNR\nAdaptive Fusion", "Hungarian match\n" + r"$w_{\mathrm{tcn}}\in[0.60,0.72]$", fc="#F3E8FF", ec=C_PURPLE, title_c="#6B21A8", tfs=5.6, sfs=4.6)
    box(79.6, 5.8, 18.2, 13.4, "Regime-Adaptive\nAlerting", "Decoupled Agree.\nPassive-Dual\n≥1.0 s age guard", fc="#FEF3C7", ec=C_ORANGE, title_c="#92400E", tfs=5.4, sfs=4.4)
    box(101.2, 24.4, 17.6, 13.4, "Submersion\nWatchdog\n(DCSW)", "Dive re-assoc.\nA/B dedup.", fc="#ECFDF5", ec=C_GREEN, title_c="#065F46", tfs=5.4, sfs=4.5)
    box(101.2, 5.8, 17.6, 13.4, "Graded Alerts", "Blue: Track\nYellow: Suspect\nRed: Confirm", fc="#FEE2E2", ec=C_RED, title_c="#991B1B", tfs=5.6, sfs=4.6)

    # Arrows
    arrow(11.65, 24.2, 14.75, 31.8, C_BLUE)
    arrow(11.65, 19.6, 14.75, 10.1, C_RED)
    arrow(29.75, 33.4, 31.75, 34.9, C_BLUE)
    arrow(29.75, 29.0, 31.75, 27.4, C_GREEN)
    arrow(51.05, 34.9, 53.15, 34.9, C_BLUE)
    arrow(51.05, 32.8, 53.15, 28.4, C_GREEN)
    arrow(51.05, 27.4, 53.15, 27.4, C_GREEN)
    arrow(29.75, 10.1, 31.75, 10.1, C_RED)
    arrow(53.45, 10.1, 55.55, 10.1, C_RED)

    # Track-level wake gate: dashed shaft + crisp solid arrowhead (clear of rising orange arrow)
    ax.plot([64.3, 64.3], [24.15, 16.45], ls="--", lw=0.85, color=C_GRAY)
    ax.add_patch(FancyArrowPatch((64.3, 17.2), (64.3, 15.65), arrowstyle="-|>", mutation_scale=7.0, lw=0.85, ls="-", color=C_GRAY))
    ax.text(63.4, 21.0, "Track wake gate (−21.6% B)", fontsize=4.5, color=C_GRAY, va="center", ha="right")

    arrow(75.45, 34.9, 79.35, 32.8, C_BLUE)
    arrow(75.45, 27.4, 79.35, 29.4, C_GREEN)
    arrow(75.45, 10.1, 79.35, 26.2, C_RED)
    arrow(88.7, 24.15, 88.7, 19.45, C_PURPLE)
    arrow(98.05, 12.5, 100.95, 12.5, C_ORANGE)
    arrow(98.05, 31.1, 100.95, 31.1, C_GREEN)
    arrow(110.0, 24.15, 110.0, 19.45, C_GREEN)

    ax.text(60.0, 0.5, "*Cascaded mode shares WiSE-FT YOLO26m; fault-tolerant mode runs independent YOLOv8m. Solo video-only Red alarms are strictly disallowed.",
            ha="center", va="bottom", fontsize=5.0, style="italic", color="#4B5563")
    _save(fig, "fig1_architecture")


def fig2_water_complementarity() -> None:
    oof = json.loads((V10 / "oof_report.json").read_text(encoding="utf-8"))
    v9 = json.loads((EX / "dual_v9/experiment_report.json").read_text(encoding="utf-8"))
    p2 = json.loads((TIM / "phase2_sota_report.json").read_text(encoding="utf-8"))
    qa = json.loads((EX / "dual_v3/supervised_v4/round7_user/quality_audit.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.82), gridspec_kw={"width_ratios": [1.32, 1.0]})

    wcs = ["aerial_sea", "pool_indoor", "open_ocean_choppy", "river_reservoir_murky"]
    labels = ["Aerial Sea\n(n=93)", "Indoor Pool\n(n=685)", "Choppy Ocean\n(n=504)", "Murky River\n(n=678)"]
    x = np.arange(len(wcs))
    w = 0.20

    tcn_v = [oof["oof_by_water_condition"][k]["V10_TCN_cal"]["roc_auc"] for k in wcs]
    mvit_v = [p2["video_baselines"]["mvit_v2_s"]["by_water"][k]["auroc"] for k in wcs]
    sem_v = [oof["oof_by_water_condition"][k]["V10_Semantic_cal"]["roc_auc"] for k in wcs]
    jnt_v = [oof["oof_by_water_condition"][k]["V10_Joint_water_adaptive_cal"]["roc_auc"] for k in wcs]

    b1 = ax1.bar(x - 1.5 * w, tcn_v, w, label="Motion TCN", color=C_BLUE)
    ax1.bar(x - 0.5 * w, mvit_v, w, label="MViT-v2-S (K400)", color=C_SKY)
    ax1.bar(x + 0.5 * w, sem_v, w, label="Dual-Scale 3D Sem.", color=C_ORANGE)
    b4 = ax1.bar(x + 1.5 * w, jnt_v, w, label="Wave-SNR Adaptive", color=C_GREEN)

    for bars in (b1, b4):
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.2f}",
                     ha="center", va="bottom", fontsize=5.1, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0.35, 1.13)
    ax1.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.axhline(0.5, ls="--", lw=0.6, color=C_GRAY, alpha=0.6)
    ax1.set_ylabel("5-Fold Group-OOF AUROC")
    ax1.set_title("(a) Four-Condition AUROC Complementarity", fontsize=7.8, pad=6)
    ax1.legend(ncol=2, loc="upper left", frameon=False, fontsize=5.8)
    ax1.grid(axis="y", lw=0.4, alpha=0.35)

    # (b) Murky water shortcut cure — academic stage names
    stages = ["Phase I\n(Pool-Dom.)", "Phase II\n(+Partial Neg.)", "Phase III\n(+Wild-Swim Neg.)"]
    xs = np.arange(3)
    tcn_m = [
        qa["zeroshot_dual_v8_on_r7"]["v8_tcn_platt"]["roc_auc"],
        v9["oof_by_water_condition"]["river_reservoir_murky"]["V9_TCN_cal"]["roc_auc"],
        oof["oof_by_water_condition"]["river_reservoir_murky"]["V10_TCN_cal"]["roc_auc"],
    ]
    jnt_m = [
        qa["zeroshot_dual_v8_on_r7"]["v8_joint_70_30_raw"]["roc_auc"],
        v9["oof_by_water_condition"]["river_reservoir_murky"]["V9_Joint_water_adaptive_cal"]["roc_auc"],
        oof["oof_by_water_condition"]["river_reservoir_murky"]["V10_Joint_water_adaptive_cal"]["roc_auc"],
    ]
    fpr_tcn = [
        qa["zeroshot_dual_v8_on_r7"]["v8_tcn_raw"]["fpr"] * 100,
        v9["oof_by_water_condition"]["river_reservoir_murky"]["V9_TCN_cal"]["thr_50"]["fpr"] * 100,
        oof["oof_by_water_condition"]["river_reservoir_murky"]["V10_TCN_cal"]["thr_50"]["fpr"] * 100,
    ]
    ax2.plot(xs, tcn_m, "-o", color=C_BLUE, lw=1.6, ms=5.5, label="TCN AUROC")
    ax2.plot(xs, jnt_m, "-s", color=C_GREEN, lw=1.6, ms=5.5, label="Adaptive Fusion AUROC")
    j_offsets = [(-2, 12), (0, 8), (0, 7)]
    t_offsets = [(14, -19), (0, -21), (0, -22)]
    for i in range(3):
        ax2.annotate(f"{tcn_m[i]:.3f}\n(FPR {fpr_tcn[i]:.0f}%)", (xs[i], tcn_m[i]),
                     textcoords="offset points", xytext=t_offsets[i],
                     ha="center", fontsize=5.4, color=C_BLUE)
        ax2.annotate(f"{jnt_m[i]:.3f}", (xs[i], jnt_m[i]),
                     textcoords="offset points", xytext=j_offsets[i],
                     ha="center", fontsize=5.7, color=C_GREEN, fontweight="bold")
    ax2.axhline(0.5, ls="--", lw=0.7, color=C_RED, alpha=0.65, label="Random (0.50)")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=6.4)
    ax2.set_xlim(-0.42, 2.35)
    ax2.set_ylim(0.08, 1.09)
    ax2.set_ylabel("AUROC")
    ax2.set_title("(b) Murky-Water Shortcut Cure", fontsize=7.8, pad=6)
    ax2.legend(loc="upper left", frameon=False, fontsize=5.8)
    ax2.grid(axis="y", lw=0.4, alpha=0.35)

    plt.tight_layout(w_pad=2.2)
    _save(fig, "fig2_water_complementarity")


def fig3_wiseft_pareto() -> None:
    y9 = json.loads((EX / "dual_v9/yolo_upgrade/yolo_v9_report.json").read_text(encoding="utf-8"))
    y10 = json.loads((V10 / "yolo11s_review_ft/yolo11s_review_report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.72))

    tags = ["base_o2m", "v9_r6r7_a035", "v9_r6r7_a050", "v9_r6r7_a065", "v9_r6r7_a100"]
    lbls = ["α=0.00 (base)", "α=0.35", "α=0.50 (selected)", "α=0.65", "α=1.00 (full FT)"]
    xs = [y9["candidates"][t]["standard"]["val_external"]["map50"] * 100 for t in tags]
    ys = [0.5 * (y9["candidates"][t]["unseen_r6"]["overall_recall_conf08_iou30"] + y9["candidates"][t]["unseen_r7"]["overall_recall_conf08_iou30"]) * 100 for t in tags]
    ax1.plot(xs, ys, "-o", color=C_BLUE, lw=1.4, ms=5.2, label="Balanced Replay WiSE-FT", zorder=3)
    v7x = y9["candidates"]["v7_wiseft_a100"]["standard"]["val_external"]["map50"] * 100
    v7y = 0.5 * (y9["candidates"]["v7_wiseft_a100"]["unseen_r6"]["overall_recall_conf08_iou30"] + y9["candidates"]["v7_wiseft_a100"]["unseen_r7"]["overall_recall_conf08_iou30"]) * 100
    ax1.scatter([v7x], [v7y], marker="x", s=55, color=C_RED, lw=1.8, label="Naive FT", zorder=4)
    ax1.annotate("Naive FT\n(−13.2 pp ext.)", (v7x, v7y), xytext=(8, -16), textcoords="offset points", fontsize=5.3, color=C_RED)
    ax1.scatter([xs[2]], [ys[2]], s=115, facecolors="none", edgecolors=C_GREEN, lw=1.8, zorder=5)

    ann_pos = [
        (xs[0] - 2.6, ys[0] - 2.0),
        (xs[1] + 1.9, ys[1] - 4.4),
        (xs[2] - 3.6, ys[2] + 3.4),
        (xs[3] + 1.2, ys[3] + 4.3),
        (xs[4] - 2.8, ys[4] + 2.8),
    ]
    for i, (lb, (tx, ty)) in enumerate(zip(lbls, ann_pos)):
        ax1.annotate(
            lb, (xs[i], ys[i]), xytext=(tx, ty),
            fontsize=5.3, ha="center", va="center",
            fontweight="bold" if i == 2 else "normal",
            color=C_GREEN if i == 2 else C_DARK,
            arrowprops=dict(arrowstyle="-", lw=0.55, color=C_GREEN if i == 2 else C_GRAY, shrinkA=1, shrinkB=3),
        )
    ax1.axvline(xs[0] - 5.0, ls="--", lw=0.7, color=C_GRAY, label="−5 pp forgetting budget")
    ax1.set_xlabel("External Maritime mAP50 (%) [Old Domain]")
    ax1.set_ylabel("Mean Unseen Split Recall@c0.08 (%)")
    ax1.set_title("(a) YOLO26m Detector WiSE-FT Pareto Curve", fontsize=7.8, pad=6)
    ax1.set_xlim(53.5, 72.5)
    ax1.set_ylim(56, 91.5)
    ax1.legend(loc="lower left", frameon=False, fontsize=5.7)
    ax1.grid(lw=0.4, alpha=0.35)

    rtags = ["base_yolo11s_coco", "rev_wiseft_a050", "rev_wiseft_a070", "rev_wiseft_a100"]
    rlbls = ["α=0.00\n(COCO)", "α=0.50", "α=0.70", "α=1.00\n(selected)"]
    r6s = [y10["candidates"][t]["unseen_r6"]["overall_recall_conf08_iou30"] * 100 for t in rtags]
    r7s = [y10["candidates"][t]["unseen_r7"]["overall_recall_conf08_iou30"] * 100 for t in rtags]
    surf = [y10["candidates"][t]["standard"]["val_surface"]["map50"] * 100 for t in rtags]
    aer = [y10["candidates"][t]["standard"]["val_aerial"]["map50"] * 100 for t in rtags]
    rx = np.arange(len(rtags))
    ax2.plot(rx, r6s, "-o", color=C_BLUE, lw=1.5, ms=5, label="Unseen Split A Recall")
    ax2.plot(rx, r7s, "-s", color=C_RED, lw=1.5, ms=5, label="Unseen Split B Recall")
    ax2.plot(rx, surf, "--^", color=C_GREEN, lw=1.3, ms=4.5, label="Surface mAP50")
    ax2.plot(rx, aer, ":d", color=C_PURPLE, lw=1.3, ms=4.5, label="Aerial mAP50")
    ax2.set_xticks(rx)
    ax2.set_xticklabels(rlbls)
    ax2.set_ylim(15, 88)
    ax2.set_ylabel("Metric (%)")
    ax2.set_title("(b) YOLO11s Verifier Ch-0 Interpolation", fontsize=7.8, pad=6)
    ax2.legend(ncol=2, loc="upper left", frameon=False, fontsize=5.7)
    ax2.grid(axis="y", lw=0.4, alpha=0.35)

    plt.tight_layout(w_pad=2.0)
    _save(fig, "fig3_wiseft_pareto")


def fig4_confinement_sensitivity() -> None:
    qa = json.loads((EX / "dual_v3/supervised_v4/round7_user/quality_audit.json").read_text(encoding="utf-8"))
    p1 = json.loads((TIM / "phase1_report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.72))

    hs = ["1.6s", "4.0s", "6.0s", "8.0s"]
    xh = np.arange(len(hs))
    cr = [qa["idea1_long_horizon_ablation_r6_r7"]["by_horizon"][h]["features"]["confinement_radius"]["auroc_smaller_is_drown"] for h in hs]
    nd = [qa["idea1_long_horizon_ablation_r6_r7"]["by_horizon"][h]["features"]["net_disp_body"]["auroc_smaller_is_drown"] for h in hs]
    st = [qa["idea1_long_horizon_ablation_r6_r7"]["by_horizon"][h]["features"]["straightness"]["auroc_smaller_is_drown"] for h in hs]
    ax1.plot(xh, cr, "-o", color=C_GREEN, lw=1.8, ms=6, label="Confinement radius", zorder=4)
    ax1.plot(xh, nd, "--s", color=C_BLUE, lw=1.3, ms=4.8, label="Net displacement", zorder=3)
    ax1.plot(xh, st, ":^", color=C_ORANGE, lw=1.3, ms=4.8, label="Straightness", zorder=3)
    cr_off = [(0, -14), (0, -15), (0, 8), (0, 8)]
    for i, v in enumerate(cr):
        ax1.annotate(f"{v:.4f}", (xh[i], v), xytext=cr_off[i], textcoords="offset points",
                     ha="center", fontsize=5.8, fontweight="bold", color=C_GREEN)
    ax1.set_xticks(xh)
    ax1.set_xticklabels(hs)
    ax1.set_xlim(-0.3, 3.3)
    ax1.set_ylim(0.50, 0.84)
    ax1.set_xlabel("Temporal Horizon (46 Human Tracks: 27 pos / 19 neg)")
    ax1.set_ylabel("Oriented AUROC (Higher = Better)")
    ax1.set_title("(a) MHCA Multi-Horizon Confinement Gain", fontsize=7.8, pad=6)
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=5.6)
    ax1.grid(axis="y", lw=0.4, alpha=0.35)

    age_rows = p1["sensitivity"]["newborn_agreement_age_s"]
    xa = [r["min_age_s"] for r in age_rows]
    ya_rec = [r["overall_red_recall"] * 100 for r in age_rows]
    ya_fa = [r["pure_neg_red_fa_per_min"] for r in age_rows]

    ax2_r = ax2.twinx()
    l1, = ax2.plot(xa, ya_rec, "-o", color=C_BLUE, lw=1.6, ms=5.5, label="Overall Red Recall (%)")
    l2, = ax2_r.plot(xa, ya_fa, "--s", color=C_RED, lw=1.6, ms=5.5, label="Pure-Neg Red FA/min")
    ax2.plot([1.0, 1.0], [55, 76.5], ls=":", lw=0.95, color=C_GRAY, zorder=1)
    ax2.text(1.04, 60.0, "Default\n(1.0 s)", fontsize=5.6, color=C_GRAY, va="center")
    ax2.set_xlabel("Minimum Track Age for Fast Agreement Red (s)")
    ax2.set_ylabel("Overall Red Recall (%)", color=C_BLUE)
    ax2_r.set_ylabel("Pure-Neg Red FA / min", color=C_RED)
    ax2.set_ylim(55, 86)
    ax2_r.set_ylim(0.0, 1.05)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["top"].set_visible(False)
    ax2.set_title("(b) Track-Age Guard Sensitivity (OOF Long Videos)", fontsize=7.8, pad=6)
    ax2.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=5.6)
    ax2.grid(axis="y", lw=0.4, alpha=0.35)

    plt.tight_layout(w_pad=2.1)
    _save(fig, "fig4_confinement_sensitivity")


def fig5_e2e_ablation_pareto() -> None:
    syn = json.loads((V10 / "r6_r8_e2e/synergy_v10_plus_report.json").read_text(encoding="utf-8"))
    p1 = json.loads((TIM / "phase1_report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.86), gridspec_kw={"width_ratios": [1.22, 1.0]})

    keys = ["E0_baseline_coupled", "E1_decouple_only", "E3_decouple_cv_conf_subm_v2", "E7_full_v10_plus"]
    xl = ["M0\nCoupled", "M1\n+Decouple", "M2\n+CV/MHCA", "M3\nFull Dual"]
    x = np.arange(len(keys))
    w = 0.30
    ov_r = [syn["r6_r8_arms"][k]["overall_strict_iou"]["red"]["recall"] * 100 for k in keys]
    t1_r = [syn["r6_r8_arms"][k]["tier1_double_unseen_strict_iou"]["red"]["recall"] * 100 for k in keys]
    neg_fa = [syn["r6_r8_arms"][k]["pure_negative"]["red_fa_per_min"] for k in keys]

    b1 = ax1.bar(x - w / 2, ov_r, w, color=C_BLUE, label="Overall Red Recall (%)")
    b2 = ax1.bar(x + w / 2, t1_r, w, color=C_GREEN, label="Tier-1 Unseen Recall (%)")
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=5.3)

    ax1_r = ax1.twinx()
    l3, = ax1_r.plot(x, neg_fa, "-D", color=C_RED, lw=1.6, ms=5.2, label="Pure-Neg Red FA/min", zorder=5)
    ax1_r.axhline(1.0, ls="--", lw=0.65, color=C_RED, alpha=0.50)
    ax1_r.text(2.50, 1.05, "1.0/min\nbudget", fontsize=4.6, color=C_RED, ha="center", va="bottom", linespacing=0.95, alpha=0.88)
    ax1_r.spines["right"].set_visible(True)
    ax1_r.spines["top"].set_visible(False)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xl, fontsize=6.5)
    ax1.set_ylim(0, 118)
    ax1_r.set_ylim(0, 2.65)
    ax1.set_ylabel("Red Event Recall (%)")
    ax1_r.set_ylabel("Pure-Neg Red FA / min", color=C_RED)
    ax1.set_title("(a) 13-Video OOF End-to-End Ablation (M0 → M3)", fontsize=7.8, pad=6)
    h1, lb1 = ax1.get_legend_handles_labels()
    ax1.legend(h1 + [l3], lb1 + [l3.get_label()], loc="upper left", ncol=2, frameon=False, fontsize=5.4)
    ax1.grid(axis="y", lw=0.4, alpha=0.3)

    e5_v10 = [r for r in p1["e5_operating_curve"] if r["votes"] == 10]
    e5c_v10 = [r for r in p1["e5_plus_confinement_curve"] if r["votes"] == 10]
    ax2.plot([r["pure_neg_red_fa_per_min"] for r in e5_v10], [r["overall_red_recall"] * 100 for r in e5_v10],
             "--o", color=C_ORANGE, lw=1.4, ms=4.8, label="Semantic-Only (v=10)")
    ax2.plot([r["pure_neg_red_fa_per_min"] for r in e5c_v10], [r["overall_red_recall"] * 100 for r in e5c_v10],
             "-^", color=C_PURPLE, lw=1.5, ms=5.2, label="Semantic + MHCA (v=10)")
    e7 = p1["e7_reference"]
    ax2.scatter([e7["pure_neg_red_fa_per_min"]], [e7["overall_red_recall"] * 100], marker="*", s=165, color=C_GREEN, zorder=6, label="M3 Dual / Ev-Trig")
    ax2.annotate("M3 Dual (0.24/m, 72.7%)\n& Ev-Trig (−21.6% B)", (e7["pure_neg_red_fa_per_min"], e7["overall_red_recall"] * 100),
                 xytext=(12, 8), textcoords="offset points", fontsize=5.4, color=C_GREEN, fontweight="bold")
    e4 = syn["r6_r8_arms"]["E4_motion_only"]
    ax2.scatter([e4["pure_negative"]["red_fa_per_min"]], [e4["overall_strict_iou"]["red"]["recall"] * 100],
                marker="s", s=50, color=C_BLUE, label="Kinematic-Only")
    ax2.set_xlabel("Pure-Negative Red FA / min (Lower is Better)")
    ax2.set_ylabel("Overall Red Event Recall (%)")
    ax2.set_title("(b) Dual vs. Single-Branch Operating Points", fontsize=7.8, pad=6)
    ax2.set_xlim(-0.08, 1.58)
    ax2.set_ylim(38, 86)
    ax2.legend(loc="lower center", ncol=2, frameon=False, fontsize=5.2, bbox_to_anchor=(0.48, 0.01))
    ax2.grid(lw=0.4, alpha=0.35)

    plt.tight_layout(w_pad=2.1)
    _save(fig, "fig5_e2e_ablation_pareto")


def fig6_case_timelines() -> None:
    """Privacy-safe SINGLE-TRACK risk timelines (eliminating max-across-tracks clutter bug)."""
    specs = {s["stem"]: s for s in build_video_specs()}
    pol = DualPolicy()
    cv = CrossVerifyPolicy(anomaly_confirm=0.45, anomaly_veto=0.25, anomaly_unknown_yellow=1.0,
                           normal_damping=0.55, passive_guard=True, semantic_person_fallback=False)
    sp = SubmersionPolicy()

    # Note: ud_09 plots A:1 (the exact alert-triggering victim track emitting decoupled Red @ 1.2 s),
    # whereas phase4's max-hit summary selected A:29 (75 GT hits, no Red @ 1.2 s).
    cases = [
        ("ud_04", "A:89", "Case P1: Ocean Passive Float (Passive-Dual @ 20.7 s)", (10.5, 23.5)),
        ("ud_09", "A:1", "Case P2: Murky River Distress (Decoupled @ 1.2 s)", (0.0, 6.5)),
        ("ub7_07", "A:4", "Case N1: Murky Wild-Swim Neg. (0 Red FA)", None),
        ("ub8_06", "A:8", "Case N2: 5 m Sea-Cliff Diving Neg. (0 Red FA)", None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.85))
    for ax, (stem, tid, title, xwin) in zip(axes.flat, cases):
        s = specs[stem]
        md = enrich_evidence_with_confinement([json.loads((CACHE / f"{stem}_motion.json").read_text(encoding="utf-8"))])[0]
        sd = json.loads((CACHE / f"{stem}_semantic.json").read_text(encoding="utf-8"))
        res = decide(associate(md["evidence"], sd["evidence"]), float(s["fps"]), int(s["frame_count"]), pol,
                     vessel_context=True, cross_verify=cv, confinement_aware=True, submersion=sp,
                     water_adaptive=True, decouple_fast_review=True, passive_dual_confirm=True)
        t_obs = sorted([o for o in res["observations"] if o["track"] == tid], key=lambda x: float(x["time"]))
        ts = [float(o["time"]) for o in t_obs]
        am = [float(o.get("action") or 0.0) for o in t_obs]
        bs = [float(o.get("semantic") or 0.0) for o in t_obs]
        jr = [float(o.get("risk") or 0.0) for o in t_obs]

        if not s["is_pure_negative"]:
            for em in s["event_meta"]:
                ax.axvspan(em["start_s"], em["end_s"], color=C_ORANGE, alpha=0.12, label="GT Distress Span")
        ax.plot(ts, am, color=C_BLUE, lw=1.35, label="Branch-A Motion Score")
        ax.plot(ts, bs, color=C_ORANGE, lw=1.35, ls="--", label="Branch-B Semantic Score")
        ax.plot(ts, jr, color=C_GREEN, lw=1.5, label="Fused Joint Risk")
        ax.axhline(0.85, ls=":", lw=0.7, color=C_RED, alpha=0.65, label="Red Thr. (0.85)")
        ax.axhline(0.60, ls=":", lw=0.7, color=C_GRAY, alpha=0.55, label="Yellow Thr. (0.60)")

        red_ts = [e["frame"] / float(s["fps"]) for e in res["events"] if e["level"] == "red" and e["track"] == tid]
        for i, rt in enumerate(red_ts):
            ax.axvline(rt, color=C_RED, lw=1.15, ls="-.", alpha=0.85, label="Red Alert" if i == 0 else None)

        ax.set_ylim(-0.04, 1.09)
        if xwin is not None:
            ax.set_xlim(*xwin)
        elif ts:
            ax.set_xlim(max(0.0, ts[0] - 0.4), ts[-1] + 0.4)
        ax.set_title(title, fontsize=7.3, pad=5)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Normalized Score")
        ax.grid(lw=0.35, alpha=0.3)

    # Collect unified legend handles across positive panel (covers all labels)
    h_all, l_all = [], []
    for ax in axes.flat:
        h, l = ax.get_legend_handles_labels()
        for hi, li in zip(h, l):
            if li not in l_all:
                h_all.append(hi)
                l_all.append(li)
    fig.legend(h_all, l_all, loc="upper center", ncol=7, frameon=False, fontsize=5.3, columnspacing=0.9, bbox_to_anchor=(0.5, 1.01))
    plt.tight_layout(rect=[0, 0, 1, 0.94], h_pad=1.35, w_pad=1.2)
    _save(fig, "fig6_case_timelines")


def fig7_metrology_cascade() -> None:
    """IEEE TIM signature 3-panel metrology figure: Reliability Diagram, Wave-Clutter Uncertainty & Cascaded Efficiency."""
    p4 = json.loads((TIM / "phase4_metrology_cascade_report.json").read_text(encoding="utf-8"))
    cal = p4["calibration_balanced_1208"]
    wt = p4["wave_clutter_terciles"]["strata"]
    casc = p4["cascaded_efficiency"]["scenarios"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.52), gridspec_kw={"width_ratios": [1.0, 1.02, 1.12]})

    # (a) Reliability diagram (OOF pre- vs post-Platt)
    ax1.plot([0, 1], [0, 1], "--", lw=0.75, color=C_GRAY, label="Ideal")
    for key, lbl, col, ls, mk in [
        ("TCN_raw", f"TCN Raw (ECE {cal['TCN_raw']['ece']:.4f})", C_SKY, ":", "o"),
        ("TCN_cal", f"TCN Cal. ({cal['TCN_cal']['ece']:.4f})", C_BLUE, "-", "o"),
        ("Semantic_cal", f"Sem. Cal. ({cal['Semantic_cal']['ece']:.4f})", C_ORANGE, "-", "^"),
        ("Joint_Adaptive_cal", f"Adapt. Cal. ({cal['Joint_Adaptive_cal']['ece']:.4f})", C_GREEN, "-", "s"),
    ]:
        pts = [(b["conf"], b["acc"]) for b in cal[key]["bins"] if b["count"] >= 15]
        ax1.plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, marker=mk, ms=3.4, lw=1.2, color=col, label=lbl)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Empirical Positive Rate")
    ax1.set_title("(a) OOF Reliability Diagram", fontsize=7.6, pad=5)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, fontsize=4.9)
    ax1.grid(lw=0.35, alpha=0.3)

    # (b) Wave-clutter uncertainty stratification (ch10 terciles)
    r_keys = ["Calm", "Moderate", "Rough"]
    rx = np.arange(3)
    w = 0.25
    t_au = [wt[k]["TCN_cal"]["auroc"] for k in r_keys]
    s_au = [wt[k]["Semantic_cal"]["auroc"] for k in r_keys]
    a_au = [wt[k]["Joint_Adaptive_cal"]["auroc"] for k in r_keys]
    bt = ax2.bar(rx - w, t_au, w, color=C_BLUE, label="Motion TCN")
    bs = ax2.bar(rx, s_au, w, color=C_ORANGE, label="Dual-Scale Sem.")
    ba = ax2.bar(rx + w, a_au, w, color=C_GREEN, label="Wave-SNR Adapt.")
    for bars in (bt, bs, ba):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.2f}",
                     ha="center", va="bottom", fontsize=4.6, rotation=90)
    ax2.set_xticks(rx)
    ax2.set_xticklabels([f"Calm\n(w={wt['Calm']['mean_w_tcn']:.2f})",
                         f"Mod.\n(w={wt['Moderate']['mean_w_tcn']:.2f})",
                         f"Rough\n(w={wt['Rough']['mean_w_tcn']:.2f})"], fontsize=6.0)
    ax2.set_ylim(0.55, 1.18)
    ax2.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_xlabel("Outer Wave-Speed Tercile")
    ax2.set_ylabel("AUROC")
    ax2.set_title("(b) Wave-Clutter Uncertainty", fontsize=7.6, pad=5)
    ax2.legend(loc="upper center", ncol=2, frameon=False, fontsize=4.7, columnspacing=0.7)
    ax2.grid(axis="y", lw=0.35, alpha=0.3)

    # (c) Cascaded Dual-Branch vs Always-On Semantic across duty cycle rho
    s1 = casc["single640_sparse_Nt1"]
    s5 = casc["tiled5_stress_Nt5.443"]
    rhos = [r["rho"] * 100 for r in s1]
    ax3.plot(rhos, [r["sem_always_ms"] for r in s1], "--o", color=C_ORANGE, lw=1.25, ms=3.4, label="Sem. Always-On (640, N=1)")
    ax3.plot(rhos, [r["cascaded_ms"] for r in s1], "-o", color=C_GREEN, lw=1.4, ms=3.6, label="Cascaded Dual (640, N=1)")
    ax3.plot(rhos, [r["sem_always_ms"] for r in s5], "--s", color=C_RED, lw=1.25, ms=3.4, label="Sem. Always-On (tiled, N=5.4)")
    ax3.plot(rhos, [r["cascaded_ms"] for r in s5], "-s", color=C_BLUE, lw=1.4, ms=3.6, label="Cascaded Dual (tiled, N=5.4)")
    ax3.plot([10, 10], [0, 435], ls=":", lw=0.7, color=C_GRAY, alpha=0.7)
    ax3.text(12, 345, "Sparse\n(ρ=10%)", fontsize=4.7, color=C_GRAY, va="top")
    ax3.set_xlim(0, 105)
    ax3.set_ylim(0, 585)
    ax3.set_xlabel("Active Semantic Duty Cycle ρ (%)")
    ax3.set_ylabel("Latency / 10 Hz Step (ms)")
    ax3.set_title("(c) Cascaded vs. Always-On Latency", fontsize=7.6, pad=5)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.54, 1.00), ncol=2, frameon=False, fontsize=4.15, columnspacing=0.8)
    ax3.grid(lw=0.35, alpha=0.3)

    plt.tight_layout(w_pad=1.6)
    _save(fig, "fig7_metrology_cascade")


def main() -> None:
    print("Regenerating all 7 de-jargonized IEEE TIM vector figures...", flush=True)
    fig1_architecture()
    fig2_water_complementarity()
    fig3_wiseft_pareto()
    fig4_confinement_sensitivity()
    fig5_e2e_ablation_pareto()
    fig6_case_timelines()
    fig7_metrology_cascade()
    print(f"Done under {OUT}", flush=True)


if __name__ == "__main__":
    main()
