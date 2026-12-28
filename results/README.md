# Sanitized Paper Evaluation Results (`results/`)

This directory contains **privacy-safe, path-sanitized JSON summaries** exported directly from the frozen experiment outputs by [`scripts/export_public_results.py`](../scripts/export_public_results.py).

- All numerical metrics, confidence intervals, and anonymous identifiers (e.g., `ud_01`, `ub7_07`) are preserved **verbatim**.
- All local filesystem paths, usernames, and non-public video filenames are normalized or redacted.
- Raw accident videos, identifiable faces, and trained model weights are **not** included in this repository.

| File | Size (bytes) | Description |
| :--- | ---: | :--- |
| [`oof_report.json`](oof_report.json) | 28,839 | V10 5-fold Group-OOF metrics (Balanced-1208 & four water-condition subsets) |
| [`decouple_23seg_report.json`](decouple_23seg_report.json) | 47,649 | 23-segment legacy maritime short-clip boundary stress test |
| [`red_fix_report.json`](red_fix_report.json) | 34,685 | Red-alert decoupling and agreement ablation report |
| [`yolo11s_review_report.json`](yolo11s_review_report.json) | 10,418 | YOLO11s ROI person verifier fine-tuning & channel-0 WiSE-FT report |
| [`yolo_v9_report.json`](yolo_v9_report.json) | 24,149 | YOLO26m WiSE-FT anti-forgetting interpolation Pareto sweep |
| [`synergy_v10_plus_report.json`](synergy_v10_plus_report.json) | 90,651 | 13-long-video strictly OOF end-to-end E0-E7 ablation report |
| [`tim_phase1_calibration_confinement.json`](tim_phase1_calibration_confinement.json) | 36,581 | IEEE TIM Phase 1: calibration metrics, confinement horizons, and diagnostics |
| [`tim_phase2_sota_baselines.json`](tim_phase2_sota_baselines.json) | 16,831 | IEEE TIM Phase 2: 6 motion sequence baselines & 4 Kinetics-400 video backbones |
| [`tim_phase4_metrology_cascade.json`](tim_phase4_metrology_cascade.json) | 42,778 | IEEE TIM Phase 4: uncertainty stratification, THOP complexity & duty-cycle latency |
| [`phase_d_nested_calibration_ci.json`](phase_d_nested_calibration_ci.json) | 5,385 | Nested out-of-fold Platt calibration & 2,000x paired group-bootstrap CIs |
| [`phase_d_ssl_dedup.json`](phase_d_ssl_dedup.json) | 501 | Self-supervised vs. supervised SHA-256 overlap deduplication audit |
| [`phase_d_yolo_dedup.json`](phase_d_yolo_dedup.json) | 804 | YOLO training manifest SHA-256 deduplication audit |
| [`v11_batch1_calibration_camera.json`](v11_batch1_calibration_camera.json) | 190,392 | V11 Batch 1: pool-guarded nested Platt calibration, camera-shift registry & DCSW wiring |
| [`v11_operating_point_replay.json`](v11_operating_point_replay.json) | 149,949 | V11 Phase B: leak-free pool-hybrid operating-point frozen 13-video replay sweep |
| [`v11_batch2_retrain_oof.json`](v11_batch2_retrain_oof.json) | 464,465 | V11 Batch 2: physics-augmented retraining group-OOF ablation (no significant gain) |
| [`v11_batch25_c3_ablation.json`](v11_batch25_c3_ablation.json) | 678,240 | V11 Batch 2.5: C3 logit-space cross-verification damping ablation (ΔBrier +0.00653, CI-proven) |
| [`v11_stage2_live_e7_c6.json`](v11_stage2_live_e7_c6.json) | 54,646 | V11 Stage 2: live 13-video E7 re-extraction rejecting the C6 retrained weights |
| [`v11_deployment_config.json`](v11_deployment_config.json) | 5,313 | V11 final production deployment config (C3 winner, full-fit Platt maps, CV policy, weight SHA-256) |
