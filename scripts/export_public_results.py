"""Export privacy-safe, path-sanitized paper evaluation JSON summaries to results/.

Preserves every numerical metric verbatim while normalizing local absolute paths
and redacting any private raw video filenames containing non-ASCII CJK characters.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"

EXPORTS: list[tuple[str, str, str]] = [
    (
        "outputs/experiments/dual_v10/oof_report.json",
        "oof_report.json",
        "V10 5-fold Group-OOF metrics (Balanced-1208 & four water-condition subsets)",
    ),
    (
        "outputs/experiments/dual_v10/decouple_23seg_report.json",
        "decouple_23seg_report.json",
        "23-segment legacy maritime short-clip boundary stress test",
    ),
    (
        "outputs/experiments/dual_v10/red_fix_report.json",
        "red_fix_report.json",
        "Red-alert decoupling and agreement ablation report",
    ),
    (
        "outputs/experiments/dual_v10/yolo11s_review_ft/yolo11s_review_report.json",
        "yolo11s_review_report.json",
        "YOLO11s ROI person verifier fine-tuning & channel-0 WiSE-FT report",
    ),
    (
        "outputs/experiments/dual_v9/yolo_upgrade/yolo_v9_report.json",
        "yolo_v9_report.json",
        "YOLO26m WiSE-FT anti-forgetting interpolation Pareto sweep",
    ),
    (
        "outputs/experiments/dual_v10/r6_r8_e2e/synergy_v10_plus_report.json",
        "synergy_v10_plus_report.json",
        "13-long-video strictly OOF end-to-end E0-E7 ablation report",
    ),
    (
        "outputs/experiments/dual_v10/tim_paper/phase1_report.json",
        "tim_phase1_calibration_confinement.json",
        "IEEE TIM Phase 1: calibration metrics, confinement horizons, and diagnostics",
    ),
    (
        "outputs/experiments/dual_v10/tim_paper/phase2_sota_report.json",
        "tim_phase2_sota_baselines.json",
        "IEEE TIM Phase 2: 6 motion sequence baselines & 4 Kinetics-400 video backbones",
    ),
    (
        "outputs/experiments/dual_v10/tim_paper/phase4_metrology_cascade_report.json",
        "tim_phase4_metrology_cascade.json",
        "IEEE TIM Phase 4: uncertainty stratification, THOP complexity & duty-cycle latency",
    ),
    (
        "outputs/experiments/dual_v10/phase_d/nested_calib_and_ci_report.json",
        "phase_d_nested_calibration_ci.json",
        "Nested out-of-fold Platt calibration & 2,000x paired group-bootstrap CIs",
    ),
    (
        "outputs/experiments/dual_v10/phase_d/ssl_dedup_report.json",
        "phase_d_ssl_dedup.json",
        "Self-supervised vs. supervised SHA-256 overlap deduplication audit",
    ),
    (
        "outputs/experiments/dual_v10/phase_d/yolo_dedup_report.json",
        "phase_d_yolo_dedup.json",
        "YOLO training manifest SHA-256 deduplication audit",
    ),
    (
        "outputs/experiments/dual_v11/batch1_report.json",
        "v11_batch1_calibration_camera.json",
        "V11 Batch 1: pool-guarded nested Platt calibration, camera-shift registry & DCSW wiring",
    ),
    (
        "outputs/experiments/dual_v11/operating_point_report.json",
        "v11_operating_point_replay.json",
        "V11 Phase B: leak-free pool-hybrid operating-point frozen 13-video replay sweep",
    ),
    (
        "outputs/experiments/dual_v11/batch2_oof_report.json",
        "v11_batch2_retrain_oof.json",
        "V11 Batch 2: physics-augmented retraining group-OOF ablation (no significant gain)",
    ),
    (
        "outputs/experiments/dual_v11/batch25_oof_report.json",
        "v11_batch25_c3_ablation.json",
        "V11 Batch 2.5: C3 logit-space cross-verification damping ablation (ΔBrier +0.00653, CI-proven)",
    ),
    (
        "outputs/experiments/dual_v11/e2e_stage2/e2e_stage2_report.json",
        "v11_stage2_live_e7_c6.json",
        "V11 Stage 2: live 13-video E7 re-extraction rejecting the C6 retrained weights",
    ),
    (
        "outputs/experiments/dual_v11/production_final/v11_deployment_config.json",
        "v11_deployment_config.json",
        "V11 final production deployment config (C3 winner, full-fit Platt maps, CV policy, weight SHA-256)",
    ),
]

_ROOT_PATTERNS = [
    re.compile(r"file:///[a-zA-Z]:[/\\]+QWENtemporary[/\\]+drone-rescue-rewrite[/\\]+", re.I),
    re.compile(r"[a-zA-Z]:[/\\]+QWENtemporary[/\\]+drone-rescue-rewrite[/\\]+", re.I),
]
_EXT_PATH_RE = re.compile(
    r"(?:file:///)?[a-zA-Z]:[/\\]+(?:QWENtemporary|Users|Downloads|drone-rescue|[^\s\"',;]+)",
    re.I,
)
_CJK_VIDEO_RE = re.compile(
    r"[^\s\"',;/\\]*[\u4e00-\u9fff][^\s\"',;/\\]*\.(?:mp4|avi|mov|mkv|webm|flv)",
    re.I,
)


def _sanitize_str(s: str) -> str:
    # First turn rewrite-root absolute paths into clean repo-relative POSIX paths.
    for pat in _ROOT_PATTERNS:
        if pat.search(s):
            s = pat.sub("", s).replace("\\", "/")

    # Redact any remaining Windows drive paths or user-home paths.
    if re.search(r"[a-zA-Z]:[/\\]", s) or "Theflowyears" in s or "theflowyears" in s.lower():
        if _EXT_PATH_RE.search(s):
            s = _EXT_PATH_RE.sub("<redacted_local_path>", s)
        s = re.sub(r"theflowyears", "<redacted_user>", s, flags=re.I)

    # Redact any raw private CJK video filenames (anonymous IDs like ud_01 are preserved).
    if _CJK_VIDEO_RE.search(s):
        s = _CJK_VIDEO_RE.sub("<redacted_video_clip>", s)

    # Collapse residual mentions of internal sibling repo path if any.
    s = re.sub(r"file:///[^\s\"')]+", "<redacted_local_uri>", s, flags=re.I)
    return s


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {_sanitize_str(str(k)): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, str):
        return _sanitize_str(obj)
    return obj


def _write_readme(exported: list[tuple[str, str, int]]) -> None:
    lines = [
        "# Sanitized Paper Evaluation Results (`results/`)",
        "",
        "This directory contains **privacy-safe, path-sanitized JSON summaries** exported directly from the frozen experiment outputs by [`scripts/export_public_results.py`](../scripts/export_public_results.py).",
        "",
        "- All numerical metrics, confidence intervals, and anonymous identifiers (e.g., `ud_01`, `ub7_07`) are preserved **verbatim**.",
        "- All local filesystem paths, usernames, and non-public video filenames are normalized or redacted.",
        "- Raw accident videos, identifiable faces, and trained model weights are **not** included in this repository.",
        "",
        "| File | Size (bytes) | Description |",
        "| :--- | ---: | :--- |",
    ]
    for dst_name, desc, size in exported:
        lines.append(f"| [`{dst_name}`]({dst_name}) | {size:,} | {desc} |")
    lines.append("")
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exported: list[tuple[str, str, int]] = []
    for src_rel, dst_name, desc in EXPORTS:
        src = ROOT / src_rel
        if not src.exists():
            raise FileNotFoundError(f"Missing source report: {src}")
        data = json.loads(src.read_text(encoding="utf-8"))
        clean = _sanitize(data)
        dst = OUT_DIR / dst_name
        dst.write_text(json.dumps(clean, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        exported.append((dst_name, desc, dst.stat().st_size))
        print(f"exported {dst_name} ({dst.stat().st_size:,} bytes)")
    _write_readme(exported)
    print(f"wrote results/README.md ({len(exported)} reports)")


if __name__ == "__main__":
    main()
