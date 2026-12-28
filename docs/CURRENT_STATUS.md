# 项目当前权威状态快照（CURRENT_STATUS）

> 更新日期：2026-12-28 | 分支：`codex/joint-rescue-v3` | 状态：**研究原型（未完成正式盲测验收，禁止作为真实生命安全救援确认依据）**

## 1. 配置与权重角色区分

| 配置文件 | 角色 | 状态 |
| :--- | :--- | :--- |
| `configs/cooperative_replay.json` | 原始默认配置（`dual_v2` 之前） | 冻结未动 |
| `configs/dual_v2.json` | `dual_v2` 诊断基线（`schema_version: 2`, `diagnostic_only: true`） | 冻结未动 |
| `configs/dual_v3.json` | `dual_v3` 诊断配置（`schema_version: 3`, 现已兼容 `run_dual.py`） | 诊断用 |
| `configs/dual_v10_research.json` | V10 研究候选配置（`schema_version: 10`, 挂载全部 V10 选项与本地权重） | 研究用（未替代默认） |

## 2. 核心指标总览（均严格来源于落盘 JSON）

| 评估层 | 关键指标 | 真实边界说明 |
| :--- | :--- | :--- |
| Balanced-1208 5-fold Group-OOF | `V10_TCN_cal` AUROC `0.7821`；`V10_Semantic_cal` `0.9004`；`V10_Joint_water_adaptive_q95cv` `0.8791`（BalAcc `79.97%`） | `Vanilla_TCN_d111` (`0.7881`) 略高于 `V10_TCN_cal`；`mvit_v2_s` (`0.9006`) 与 `Ours_DualScale_2048d` (`0.9004`) 置信区间跨 0；`pool_indoor` 92.1% 正例；航拍正例仅 24 窗 |
| 13 段长视频端到端（OOF） | `M0 → M3`: Red `6/11 → 8/11 (72.7%)`，Tier-1 `1/6 → 4/6`，纯负 Red FA `1.67 → 0.24/min`（`-85.7%`） | `aerial_sea = 0`；总体 Yellow FA `71.81/min`（纯负 `20.96/min`）；总体 Red FA `5.40/min`；5 段 Tier-1 曾用于 WiSE-FT `α` 选型（非零接触盲测） |
| 23 段历史海事短片回归 | 全线 `R 0/9`；`wiseft_newrev_E7` Red FA `0.00/min` | 诊断边界，未达海事验收 |
| 正式独立盲测（发布方标注） | `0/30` 事件、`0/10` 独立正例组、`0/5h` 背景 | **未通过 / 数据缺口待补**（见 [phase_d_blind_and_next_gen_plan.md](phase_d_blind_and_next_gen_plan.md)） |

## 3. 全生命周期审计整改进度（2026-12-27）

- **Phase A（卫生/合规/盘点）**：生成 [ARCHIVE_CLEANUP_INVENTORY.md](ARCHIVE_CLEANUP_INVENTORY.md)（未删除 `outputs/` 或 `data/`）；清理过期 `paper_tim/build*.log`；归位 `yolo26n.pt` 与复制 `yolo11s.pt` 至 `weights/pretrained/`（单仓独立）；补齐 `NOTICE`、`THIRD_PARTY_LICENSES.md`；移除 `requirements-rescue-cu126.txt` OpenCV 双包冲突；脱敏 `v3_ingest_user_drowning.py` / R7 / R8 硬编码用户名路径；更新 `.gitignore` 与 `pyproject.toml`。
- **Phase D1（数据去重与嵌套校准）**：产出零重叠 SSL 清洗清单（`sup ∩ ssl_clean = 0`）、SHA-256 去重 YOLO 清单、以及嵌套按折 Platt 校准与 `Joint vs Semantic` / `V10_TCN vs Vanilla_TCN` 配对 Bootstrap CI（位于 `outputs/experiments/dual_v10/phase_d/`）。
- **Phase B（三套论文勘误与重编）**：修正错误目标红误报 `+10/+10`（总 `+20`）、YOLO11s `α=1.00` 纯微调 vs `α=0.70` 插值归因、补齐强制声明（Funding/COI/Ethics/Data & Code/AI Disclosure）、统一 BibTeX/图表/字体/页数（IEEE TIM 英文稿保持 12 页）。
- **Phase C（安全/Bug/测试/CI）**：修复 `run_dual.py` 盲测路径穿越、`dual_calibration.py` 命令白名单、`dual_v3/v10` 配置路由、`confinement.py` 多目标光流补偿、`SubmersionWatchdog` 空帧推进与重浮半径上限、`joint.py` 有效帧掩码与 `normality` 参数校验、`dual.py` 30 Hz 时间戳投票、`normality.py` 空掩码与 `groups_target`、`video_clip.py` 灰度图与线程锁、新增 `tests/test_audit_remediation.py` 与 `.github/workflows/ci.yml`。

## 4. V11 / C3 发布迭代（v2.1.0，2026-12-28）

- **零重训发布**：生产权重与 V10/v2.0.0 字节一致（SHA-256 固化于 `outputs/experiments/dual_v11/production_final/v11_deployment_config.json`，脱敏副本 `results/v11_deployment_config.json`）；收益全部来自校准与决策层修复。
- **Batch 1**：泳池守卫嵌套 Platt（`a_lo=0.20`）使泳池 TCN ECE `0.1228→0.0316`（ΔECE `+0.0912`，CI `[+0.00007,+0.09936]`）；相机偏移注册表接入 DCSW，潜没误报 `1/0→0/0`。
- **Phase B**：无泄漏泳池混合工作点 `pool_hybrid_platt_map`（默认）恢复 `8/11` 与 `4/6` Tier-1 红报召回（回放红误报 45 对 43）；可选 `0.75×` FPR 档红误报降 `34.9%`（实测 28）但 Tier-1 `3/6`。
- **C3（发布胜者）**：logit 域交叉核验阻尼 `p=1.0`，唯一 CI 显著联合收益 ΔBrier `+0.00653`（CI `[+0.00070,+0.01286]`）；ECE `0.0729→0.0539`、BalAcc `80.30%→81.46%`、AUROC 无显著变化；`p=1.5` 因远海/浑浊河流 AUROC 显著回退被否决。
- **诚实阴性结果**：四组物理增强重训无显著 OOF 收益；13 段实测重抽取否决 C6 重训权重（丢失 ud_09 Tier-1 红报，红误报 50 对 43），重训路线关闭。
- **测试**：本地核心套件 15 文件 223 通过；CI 核心清单扩至 12 文件。第 2 节 V10 冻结表保持不变（V11 数字见 `results/v11_*.json`）。

## 5. 历史快照文档索引

以下文档保留原始时间戳，顶部已加历史快照提示：
- [audit-1215.md](audit-1215.md)（2026-12-15 `dee2fac` 审计）
- [dual-v2.md](dual-v2.md)（2026-12-16 `dual_v2` 研究版）
- [v3-data-catalog.md](v3-data-catalog.md)（2026-12-24 V3 初始清点）
- [paper-experiments-v10.md](paper-experiments-v10.md)（V5–V10 实验报告，已同步更正默认配置与对照说明）
