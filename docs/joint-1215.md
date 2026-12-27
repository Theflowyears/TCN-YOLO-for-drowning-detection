# 2026-12-15 联合识别算法修复、数据分检与受控消融实验

本轮在 `drone-rescue-rewrite` 的新分支 `feat/joint-rescue-optimization` 上运行，实验产物保存于 `outputs/experiments/joint_1215/`。历史权重、[`configs/cooperative_replay.json`](../configs/cooperative_replay.json) 以及 `rescue_v2_1212`、`joint_1214` 目录均保持未改动。

**结论与准入判断：7 项正式验收阻断条件（`blockers`）仍然全部存在，不切换生产/默认配置，保留原配置与离线研究。** 但本轮通过代码级根因修复与受控消融，首次定量证实了三项关键机制改善：单检测器 + `review_scale=3` 局部放大复核解除了航拍小目标的零复核死锁、均衡样本修复了 YOLO 精确率倒退（`mAP50` 创下各单类平衡版本最高 `50.4%`）、且推理耗时较 12/14 双检测器方案下降 **18.1%**。

---

## 一、仓库收口与根因代码修复

### 1. 仓库整理与卫生修复
- 新建分支 `feat/joint-rescue-optimization`，将此前积压的 104 项未跟踪/未提交改动拆分为 4 个原子提交（`00a00f0`、`5b93fe4`、`3c5aadd`、`64c4c28`），工作区恢复干净。
- 修复 [`web-ui/js/replay.js`](../web-ui/js/replay.js#L7) 缺少 `raised_motion` 告警原因文案的问题，避免 12/14+ 结果在前端渲染出 `undefined`。
- 更新 [`README.md`](../README.md)，补充 12/12–12/15 实验报告链接，并将网页回放描述更正为“离线回放冻结真实 DVIDS 片段”。
- 重构 [`src/drone_rescue/inference/cooperation.py`](../src/drone_rescue/inference/cooperation.py) 中 `TemporalPriorityGate.update`，抽取共享校验逻辑，消除先调用 `super().update` 再覆写 `history[-1]` 的耦合写法，保持数值完全等价。

### 2. 四项算法与工程缺陷修复（提交 `1105743`）
1. **扩展 TCN 时序感受野（1.3s → 2.9s / 3.2s）**：[`scripts/build_dense_motion.py`](../scripts/build_dense_motion.py) 支持 `--window 32`，[`scripts/pretrain_motion_tcn.py`](../scripts/pretrain_motion_tcn.py) 支持 `--dilations 1,2,4`（感受野 29 步）。
2. **恢复水面分支 `--relative` 不变性并测试 OOF 温度校准**：[`scripts/train_joint_priority.py`](../scripts/train_joint_priority.py) 修复水面分支遗漏 `--relative` 的问题；[`scripts/train_paired_motion.py`](../scripts/train_paired_motion.py) 新增 `--label-smoothing` 与分组留出温度校准 `--calibrate-temperature`（当可用正/负分组少于 2 组时自动回退 `1.0` 并记录 `skipped_insufficient_groups`）。
3. **打通 `review_scale` 配置传递并扩大局部放大视野**：[`scripts/run_frozen_cooperation.py`](../scripts/run_frozen_cooperation.py) 修复从配置文件读取 `review_scale` 的路径；[`src/drone_rescue/inference/joint.py`](../src/drone_rescue/inference/joint.py#L397) 将局部 ROI 最小半边长由 `24px` 扩至 `48px`，防止极小目标放大后缺乏人体与水面上下文。
4. **修正无法触达的 `credit=20 / fast=20` 校准搜索空间**：[`scripts/calibrate_graded.py`](../scripts/calibrate_graded.py) 与 [`scripts/report_joint_priority.py`](../scripts/report_joint_priority.py) 将阈值与积分搜索收窄到实际演练窗口可达范围（`confirm` 含 `0.70–0.92`，`credit` 上限降至 `10–12`、`fast <= 6`）。

---

## 二、33 段本地 DVIDS 视频分检与外库核查（提交 `2ee1773`）

使用新增脚本 [`scripts/triage_local_dvids.py`](../scripts/triage_local_dvids.py) 对 `history_1214.json` 中 33 段尚未标注角色的公有领域 DVIDS 视频完成了全量 SHA-256 校验、历史 14 份评估清单零重合校验、稀疏 1 fps YOLO 人员检测与关键帧抽样：

- **独立切分建议（全部保持 `reviewed: false`、`auto_proposal: true`，未伪造任何签收）**：
  - `train_candidate`（17 段）：优先覆盖航拍/直升机吊运与主动/被动溺水演练，用于补足航拍分支无真实演练正例的缺口。
  - `blind_test_candidate`（16 段）：严格隔离保留作独立盲测候选集（每段均检测到可见人员帧）。
- **人工离线复核入口**：
  - 33 段视频离线预览与时间戳索引页：`outputs/experiments/joint_1215/dvids_triage/index.html`（清单 `inventory.json`）。
  - 12/14 外部隔离区图像复核页（2,472 张：SeaDronesSee 2,200 + Buoys 272）：`outputs/experiments/joint_1214/review/index.html`（当前正式签收仍为 0）。

---

## 三、受控重训与消融结果

### 1. 检测器均衡微调（`yolo11s_v2`）
针对 12/14 训练集（8,000 张）中 `maritime_pretraining` 占比高达 57.8% 导致精确率跌至 43.16% 的问题，构建 `outputs/experiments/joint_1215/detection/balanced_v2.yaml`（4,828 张干净图片：3,070 张核心水岸/SeaDronesSee/ComplexSea + 1,758 张分层抽样航拍 MOBDrone，零测试日泄漏），从 `rescue_v2_1212/balanced_s` 微调 5 轮：

| 检测模型 | 训练集规模 | 验证集 P | 验证集 R | mAP50 | mAP50–95 | 说明 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 12/12 `YOLO11n` (`balanced`) | 3,794 | 54.78% | 44.58% | 48.72% | 18.87% | 旧单检测器 |
| 12/12 `YOLO11s` (`balanced_s`) | 3,794 | 47.64% | 49.13% | 45.40% | 17.57% | 12/14 副检测器 |
| 12/14 `YOLO11n` (`joint_1214`) | 8,000 | 43.16% | **51.74%** | 42.68% | 15.08% | 密集相邻帧失衡 |
| **12/15 `YOLO11s_v2` (`balanced_v2`)** | **4,828** | **53.14%** | **50.31%** | **50.35%** | **19.19%** | **本轮唯一单检测器** |

> 资源诚实记录：因与 CPU 侧 TCN 训练并发执行，`yolo11s_v2/resources.log` 的 377 次采样中最低可用内存 `3.81 GiB`、最低空闲显存 `4.16 GiB`，GPU 利用率超过 80% 占 `120/377` 次，未持续守住 20% 日常性能余量。

### 2. 长视野时序自监督与多臂消融
- **自监督编码器（`dilations=(1,2,4)`）**：`encoder16_rf29.pth` 最佳验证损失 `0.10898`；`encoder32.pth`（`ssl32` 7,517 窗口、35,667 唯一训练帧）最佳验证损失 **`0.10843`**，均优于 12/14 的 `0.11017`。
- **OOF 温度校准诊断**：`drills` / `drills32` 水面分支仅有 3 个正例组，`group_oof_3fold` 均触及上限 `4.0`（压低概率输出），而航拍分支仅有 1 个正例组（`mobdrone:official_training` 漂浮代理），按保护机制回退至 `T=1.0`。因此设置 `T=1.0`（`--label-smoothing 0.02`）与校准组对照，严格按开发集（`val`）排序优选。

| 消融臂（均单检测器 `YOLO11s_v2` + 双路 `--relative`） | 开发集选定策略 | `val` 黄 (命中 / 误报) | `val` 红 (命中 / 误报) | `test` 黄 (命中 / 误报) | `test` 红 (命中 / 误报) |
| --- | --- | ---: | ---: | ---: | ---: |
| 12/12 冻结严格基线 (`median`) | — | — | — | 2/4 (7) | 1/4 (0) |
| 12/14 双检测器候选 (`dual_field/combined`) | `combined` | 4/5 (11) | 1/5 (0) | 2/4 (4) | 1/4 (0) |
| `arm_a_t1_s42_roi3` (`w16`, `T=1.0`, `roi=3`) | `raised` | 3/5 (8) | 2/5 (5) | 1/4 (5) | 0/4 (0) |
| `arm_a_t1_s42_noroi` (`w16`, `T=1.0`, `no roi`) | `raised` | 3/5 (8) | 2/5 (5) | 1/4 (5) | 0/4 (0) |
| `arm_a_t1_ens_roi3` (`w16`, 3 种子集成, `roi=3`) | `sustained` | 3/5 (9) | 1/5 (0) | 1/4 (7) | 0/4 (0) |
| `arm_a_cal_s42_roi3` (`w16`, `T=4.0`, `roi=3`) | `calibrated` | 3/5 (8) | 1/5 (0) | 1/4 (4) | 0/4 (0) |
| **`arm_b_t1_s42_roi3` (`w32`, `T=1.0`, `roi=3`, 优选)** | **`fixed`** | **3/5 (9)** | **2/5 (0)** | **1/4 (2)** | **0/4 (0)** |
| `arm_b_t1_ens_roi3` (`w32`, 3 种子集成, `roi=3`) | `sustained` | 3/5 (7) | 1/5 (0) | 0/4 (1) | 0/4 (0) |
| `arm_b_cal_s42_roi3` (`w32`, `T=4.0`, `roi=3`) | `calibrated` | 3/5 (8) | 0/5 (0) | 0/4 (3) | 0/4 (0) |

### 3. 逐事件归因与机制验证
对比 4 起回归事件在 12/14 候选与本轮消融下的观测证据（见 [`assess_vs_1214.json`](../outputs/experiments/joint_1215/assess_vs_1214.json)）：

1. **`review_scale=3` 彻底打通航拍小目标复核**：在 `mobdrone:publisher_test_day` 上，关闭局部放大的 `arm_a_t1_s42_noroi` 复核帧数为 **`0/22`**（`no_person_verification`）；开启 `review_scale=3` 后，`arm_a_t1_s42_roi3` 与 `arm_b_t1_s42_roi3` 均提升至 **`16/22`** 帧通过复核！该片最终未报（`max_action=0.026`）完全源于航拍 TCN 仅有一个漂浮代理正例组，而非人员复核漏人。
2. **恢复 `--relative` 显著压低误报并挽回海湾近景事件**：
   - `dvids:dillard_san_francisco_bay_2023` 在 12/14 仅得 `max_action=0.606`、`max_verified_risk=0.350`、`strong_frames=0`；本轮 `arm_a_t1_s42_roi3` 恢复至 **`max_action=0.955`、`max_verified_risk=0.927`、`strong_frames=5`**，`arm_b_t1_s42_roi3` 达到 **`max_action=0.770`、`max_verified_risk=0.754`** 并命中黄色告警；全回归集黄色误报由 12/12 的 7 次、12/14 的 4 次进一步降至 **2 次**。
   - 但 `dvids:954300` 两段艇上救援在强制 `WaterMotionTCN` 去除绝对亮度与画面纵坐标并扩窗至 29 步后，`max_action` 由 `0.824 / 0.904` 降至 `0.218 / 0.169`（选定方案回归红命中 `0/4`）。这证明仅靠 **3 个水面正例组** 无法支撑相对运动表示下的泛化，继续扩充独立正例场次是不可替代的前提。

---

## 四、推理速度、直接推理一致性与准入阻断

- **4 段基准视频耗时对比（[`check_manifest.json`](../outputs/experiments/joint_1214/check_manifest.json)，共 570 帧源视频）**：
  - 12/14 双检测器方案（`joint_1214/research_candidate.json`）：**`32.69s`**
  - 12/15 单检测器 + `review_scale=3`（`joint_1215/research_candidate.json`）：**`26.78s`**（提速 **18.1%**）
- **缓存回放与直接推理一致性**：4 段视频直接重跑与 `selected_result.json` 的 609 条观测逐帧对齐，风险分最大差值 `max_diff = 0.0`，所有告警状态切换 `events_equal = true`（见 `outputs/experiments/joint_1215/parity.json`）。
- **7 项正式准入阻断（`assess_vs_1212.json` & `assess_vs_1214.json` 均返回退出码 2）**：
  - `three_data_targets_unverified`、`not_an_independent_blind_test`、`unverified_training_lineage`、`insufficient_independent_groups_events_or_background`、`yellow_recall`、`red_recall_gain_not_proven`、`paired_delay` 仍全部处于阻断状态，因此不修改 [`configs/cooperative_replay.json`](../configs/cooperative_replay.json)。

---

## 五、复现与下一步人工接力

```powershell
Set-Location <path-to-repo>
$py = (Resolve-Path '..\drone-rescue-detection\.venv\Scripts\python.exe').Path
& $py -m pytest -q
# 打开两份离线审阅页完成人工标框与角色签收：
# 1) outputs/experiments/joint_1215/dvids_triage/index.html （33 段本地 DVIDS 切分建议）
# 2) outputs/experiments/joint_1214/review/index.html        （2,472 张外部隔离图片）
```

人工复核时优先从 `dvids_triage` 中标注 `train_candidate`（如 `488294`、`644728`、`743305`、`757220`、`964171`）以补齐航拍与无举手正例，再冻结 `blind_test_candidate` 建立独立盲测集。
