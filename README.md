# TCN-YOLO for Drowning Detection (`v2.1.0`)

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![CI](https://github.com/Theflowyears/TCN-YOLO-for-drowning-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Theflowyears/TCN-YOLO-for-drowning-detection/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v2.1.0-brightgreen.svg)](https://github.com/Theflowyears/TCN-YOLO-for-drowning-detection/releases/tag/v2.1.0)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776ab.svg)](pyproject.toml)

Official research codebase for **"Dual-Branch Motion-Semantic Visual Measurement and Regime-Adaptive Alerting for Multi-Condition Drowning Monitoring"**.

> **Versioning note:** `v2.1.0` is a zero-retraining calibration/decision-layer iteration: all production weights are byte-identical to the frozen `v2.0.0` dual-branch baseline (SHA-256 pinned in [`v11_deployment_config.json`](results/v11_deployment_config.json)). The prior single-branch release (`v1.0.0-snapshot`, September 2026) is preserved on Git tag [`v1.0.0-legacy`](https://github.com/Theflowyears/TCN-YOLO-for-drowning-detection/releases/tag/v1.0.0-legacy).

---

## Overview

Automated drowning monitoring across **indoor pools, turbid rivers, choppy coastal seas, and aerial viewpoints** faces wave clutter, environmental domain shortcuts, silent passive floating, and severe operator alert fatigue. This framework pairs:

- **Branch A (Primary, TCN-gated):** WiSE-FT anti-forgetting detector adaptation (`YOLO26m`), local ROI person verification (`YOLO11s`), a reproducible **32-d wave-compensated optical-flow & trajectory descriptor** separating outer-ring background wave speed from net excess body speed, a **3-seed multiscale causal TCN** (`0.257 M` params, `0.0075 GFLOPs`), a causal **normal-swimming anomaly autoencoder** (`S_anom`), and a **Multi-Horizon Kinematic Confinement Analyzer (MHCA, 4/6/8 s)**.
- **Branch B (Event-triggered Semantic Verification):** Dual-scale `Swin3D-T` + `R(2+1)D-18` (2048-d embedding) with **no solo Red alert authority**, operating either in *cascaded mode* (sharing Branch-A proposals) or *fault-tolerant mode* (independent `YOLOv8m` tracker).
- **Regime-Adaptive Fusion & Alerting:** Bounded wave-SNR logit fusion (`w_tcn in [0.60, 0.72]`), normality-deviation cross-verification, decoupled fast agreement, passive-dual confirmation for silent floating, and a **Drift-Compensated Submersion Watchdog (DCSW)**.

![Dual-branch motion-semantic drowning detection architecture](docs/assets/fig1_architecture.png)

---

## Key Quantitative Results

All numbers below are exported verbatim in sanitized JSON summaries under [`results/`](results/README.md) under strictly source-isolated **5-fold Group-OOF** evaluation (113 human-signed videos, 107 source groups, max single-group share `4.20% <= 15%`).

| Benchmark / Metric | Result | Source JSON |
| :--- | :--- | :--- |
| Murky-river shortcut inversion cure (`TCN AUROC`) | `0.2977` → **`0.8008`** (`FPR 75.56%` → `33.81%`) | [`oof_report.json`](results/oof_report.json) |
| Balanced-1208 group-OOF (`Semantic` / `Adaptive Joint`) | **`82.21%`** BalAcc (`AUROC 0.9004`) / `79.97%` (`FPR 12.37%`) | [`oof_report.json`](results/oof_report.json) |
| Group-macro BalAcc vs. Kinetics-400 `MViT-v2-S` | **`+6.52 pp`** under identical group-OOF splits | [`tim_phase2_sota_baselines.json`](results/tim_phase2_sota_baselines.json) |
| Calibration ECE (Platt, adaptive vs. fixed `70/30`) | **`0.0601`** vs. `0.0765` (nested `a_lo=0.20` TCN ECE `0.0722`) | [`phase_d_nested_calibration_ci.json`](results/phase_d_nested_calibration_ci.json) |
| Wave-SNR adaptive vs. fixed `70/30` fusion | **`ΔAUROC = +0.0122`** (95% CI `[+0.0061, +0.0198]`) | [`oof_report.json`](results/oof_report.json) |
| 13-long-video triple-unseen Red recall (`E0` → `E7`) | `1/6 (16.7%)` → **`4/6 (66.7%)`** (overall `6/11` → `8/11`) | [`synergy_v10_plus_report.json`](results/synergy_v10_plus_report.json) |
| Pure-negative Red FA/min (`E0` → `E7`, real swimmers) | `1.67` → **`0.24 / min`** (`-85.7%`; `0` Red on swimmers) | [`synergy_v10_plus_report.json`](results/synergy_v10_plus_report.json) |
| Cascaded sparse monitoring (`ρ=10%`, `640²`, `N_t=1`) | **`37.95 ms`** (`26.35 Hz`, **`1.98×`** speedup, `2.75×` fewer FLOPs) | [`tim_phase4_metrology_cascade.json`](results/tim_phase4_metrology_cascade.json) |
| **V11 C3** logit-space CV damping (`p=1.0`, group-OOF) | **`ΔBrier +0.00653`** (95% CI `[+0.00070, +0.01286]`); ECE `0.0729` → **`0.0539`**; BalAcc `80.30%` → **`81.46%`** | [`v11_batch25_c3_ablation.json`](results/v11_batch25_c3_ablation.json) |
| V11 pool-guarded nested Platt (pool TCN ECE) | `0.1228` → **`0.0316`** (ΔECE `+0.0912`, CI `[+0.00007, +0.09936]`); DCSW submersion FA `1/0` → **`0/0`** | [`v11_batch1_calibration_camera.json`](results/v11_batch1_calibration_camera.json) |
| V11 honest negative: live C6 retrain re-extraction | **Rejected** — Tier-1 Red hit lost, Red FAs `50` vs. `43` → original weights retained | [`v11_stage2_live_e7_c6.json`](results/v11_stage2_live_e7_c6.json) |

---

## Repository Structure

```text
.
├── src/drone_rescue/          # Core library (tracking, temporal TCN, normality AE, MHCA, DCSW, dual fusion)
├── scripts/                   # Training, OOF evaluation, WiSE-FT, deduplication, and sanitized export scripts
├── configs/                   # Replay & research configs (dual_v10_research.json, dual_v2.json, etc.)
├── results/                   # 18 privacy-safe, path-sanitized JSON evaluation summaries + README index
├── tests/                     # Automated unit & governance test suite
├── web-ui/                    # Zero-dependency offline replay viewer (public-domain US DVIDS demo clips)
├── docs/                      # Architecture diagram, status report, data protocols, and experiment notes
├── .github/workflows/ci.yml   # Automated hygiene & core CPU unit-test CI
├── CITATION.cff               # Machine-readable citation metadata
├── LICENSE                    # GNU AGPL-3.0
├── NOTICE                     # Copyright & redistribution notice
└── THIRD_PARTY_LICENSES.md    # Upstream package, model, and dataset license matrix
```

---

## Quickstart

### 1. Environment & Core Unit Tests

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -U pip
pip install numpy scipy PyYAML Pillow matplotlib opencv-python-headless pytest
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

PYTHONPATH=src:. pytest -q \
  tests/test_audit_remediation.py \
  tests/test_dual.py \
  tests/test_dual_governance.py \
  tests/test_normality_cross_verify.py \
  tests/test_v9_algorithms_and_pipeline.py \
  tests/test_v3_identity_votes.py \
  tests/test_v3_supervised_v4.py \
  tests/test_v3_limitations_fixed.py \
  tests/test_v11_batch1_fixes.py \
  tests/test_v11_batch2_fixes.py \
  tests/test_v11_batch25_fixes.py \
  tests/test_v11_production_export.py
```

For full GPU training/inference, see [`pyproject.toml`](pyproject.toml) and [`requirements-rescue-cu126.txt`](requirements-rescue-cu126.txt).

### 2. Inspect Sanitized Paper Results

```bash
cat results/README.md
```

To regenerate `results/` from local experiment outputs (if you have local runs under `outputs/`):

```bash
python scripts/export_public_results.py
```

### 3. Run Dual-Branch Inference / Replay CLI

```bash
# Joint inference (requires locally supplied model weights matching configs/dual_v10_research.json)
python scripts/run_dual.py join --help
python scripts/run_dual.py replay --help
```

### 4. Offline Public-Domain Web Replay Viewer

The `web-ui/` directory includes a zero-dependency interactive replay viewer bundled exclusively with public-domain US DVIDS training clips:

```bash
python -m http.server 8734 --directory web-ui
# Open http://localhost:8734/
```

---

## Privacy, Data Availability & Honest Limitations

- **No raw accident media or trained weights:** Due to human-privacy protections and third-party rights, raw drowning accident videos, identifiable frames, and trained model weights are **not** redistributed in this repository. Only source code, deduplication/split protocols, unit tests, public-domain demo replays, and abstract numerical JSON summaries are included.
- **Open technical boundaries:**
  1. Aerial-sea drowning positives remain scarce (`24` Tier-A windows; surface/aerial TCN backbone shared).
  2. Crowded positive-scene passive-dual confirmation trades higher Red recall for `+20` total Red FAs (`+10` wrong-target / `+10` outside-interval vs. `E3`).
  3. On legacy 23-segment very short maritime clips (1.4–10.1 s), Red recall remains `0/9` (`0.00/min` Red FA under full anti-forgetting stack) due to temporal-aperture limits.
  4. Formal operational certification still requires an independent third-party publisher-annotated blind benchmark (`>=30` events, `>=10` source groups, `>=5 h` background).

---

## 中文简介

本项目为论文《面向多水域条件的双分支运动-语义视觉测量与工况自适应溺水告警方法》的官方开源代码仓库（`v2.1.0`）。系统保留轻量因果运动学主干分支（WiSE-FT YOLO26m + YOLO11s 局部复核 + 32 维波浪补偿光流描述符 + 3 种子多尺度因果 TCN + 正常游泳异常度自编码器 + 多尺度运动受限度分析器 MHCA），并引入按事件触发的 3-D 语义验证分支（双尺度 Swin3D-T + R(2+1)D-18，无独立报红权限），通过有界波浪 SNR 融合与漂移补偿潜没看门狗（DCSW）实现分级预警。

- 历史单分支快照 `v1.0.0-snapshot` 保留在标签 [`v1.0.0-legacy`](https://github.com/Theflowyears/TCN-YOLO-for-drowning-detection/releases/tag/v1.0.0-legacy)；`v2.1.0` 为零重训迭代（权重与 `v2.0.0` 字节一致），核心收益：C3 logit 域交叉核验 ΔBrier `+0.00653`（CI 显著）、泳池守卫校准 ECE `0.1228→0.0316`、潜没误报清零；重训路线经实测否决并如实披露。
- `results/` 提供 18 份脱敏后的纯数值评估汇总 JSON；出于隐私与版权保护，**不公开原始溺水事故视频、含人脸画面与训练权重**。

---

## Citation

```bibtex
@software{theflowyears2026tcn_yolo_drowning,
  author    = {Theflowyears},
  title     = {Dual-Branch Motion-Semantic Visual Measurement and Regime-Adaptive Alerting for Multi-Condition Drowning Monitoring},
  version   = {2.1.0},
  year      = {2026},
  url       = {https://github.com/Theflowyears/TCN-YOLO-for-drowning-detection}
}
```

## License

This repository is distributed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for upstream dependency and dataset compliance details (`ultralytics` AGPL-3.0, IDRA LGPL-3.0, SeaDronesSee CC0-1.0).
