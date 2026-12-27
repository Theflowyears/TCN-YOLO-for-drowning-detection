# 2026-12-16 三层协同优化、多尺度视频行为识别与全链路验收实验

本轮在 `drone-rescue-rewrite` 分支 `feat/joint-rescue-optimization` 上运行，实验产物保存于 `outputs/experiments/joint_1216/`。默认生产配置 [`configs/cooperative_replay.json`](../configs/cooperative_replay.json) 以及历史归档目录 `outputs/experiments/{rescue_v2_1212,joint_1214,joint_1215}/` 均保持未改动。

**结论与准入判断**：
- **Layer 1（方案 A 双验证集检测 + 异构复核）已全面达标**：主检测器 `yolo26m_v8_dual768_s2`（`best_o2m.pt`）在 `surface_val` 达 `mAP50 = 0.6118`、`AP@30 = 0.7921`（超越 `0.60 / 0.75` 目标），在 `aerial_val @768` 达 `mAP50 = 0.8552`、`Recall = 0.8878`（超越 `0.75 / 0.75` 目标）；异构复核器 `yolov8m_v8_reviewer` 在全 23 段诊断片上实现 **9/9（100%）** 救援事件目标连续复核跟踪。
- **Layer 2（零泄漏 5 折分组留出行为识别）已全面达标**：无论纯运动学基线 `WaterMotionStdKinTCN`（`surface 0.7706 / 0.8233`, `aerial 0.8011 / 0.8661`, `overall 0.7988 / 0.8530`）还是新集成的多尺度时空骨干 `swin3d_r2p1d_ms_v1`（**`surface 0.7701 / 0.8876`, `aerial 0.8441 / 0.8432`, `overall 0.7969 / 0.8747`**，48 个历史/盲测隔离分组零重合），均同时通过 `Balanced Accuracy ≥ 0.75` 与 `ROC-AUC ≥ 0.80`。
- **Layer 3（端到端诊断视频事件召回）测试集突破至 75%，开发集仍未收口**：仅在 `val` 上校准策略后，`test` 回归集 **Yellow = 3/4 (75.0%)、Red = 3/4 (75.0%)、红警误报 = 1 次 (`0.6904/min ≤ 1.0/min`)**（首次攻克 `mobdrone:publisher_test_day` 60m 高空被动漂浮 `test [03]` 与两段 `954300` 艇上救援），显著优于 12/12（`1/4`）、12/14（`1/4`）与 12/15（`0/4`）；但 `val` 开发集为 **Yellow = 3/5 (60.0%)、Red = 2/5 (40.0%, `0.00/min`)**（`val [05]` 俯卧被动漂浮与 `val [06]` 急流在 `0 FA` 约束下未能拉起红警），且人工正式复核尚未签收，**暂不切换 [`configs/cooperative_replay.json`](../configs/cooperative_replay.json)**。
- **工程验证与一致性全绿**：4 段直接推理与缓存回放一致性 `max_diff = 0.0`、`events_equal = true`；双仓库全量单测 `drone-rescue-rewrite` **296 passed**、`drone-rescue-detection` **239 passed**。

---

## 一、Layer 1：双验证集目标检测（方案 A）与异构复核

### 1. 数据清洗与检测器训练
- 通过 [`scripts/build_v8_detection_dataset.py`](../scripts/build_v8_detection_dataset.py) 构建干净均衡训练集 `outputs/experiments/joint_1216/detection_v8/`（`dual_train = 7,812` 张：`surface_train = 4,885` + `aerial_train = 2,927`；去重、零 `DJI_0804`、零验证集重叠），保留 `surface_val`（285 张 / 489 框）与 `aerial_val`（162 张 / 928 框）。
- 训练两套单类 `person` 异构模型：
  - 主检测器：`outputs/experiments/joint_1216/yolo26m_v8_dual768_s2/detector/weights/best_o2m.pt`（[dual_val_eval_o2m.json](../outputs/experiments/joint_1216/yolo26m_v8_dual768_s2/dual_val_eval_o2m.json)）
  - 异构复核器：`outputs/experiments/joint_1216/yolov8m_v8_reviewer/detector/weights/best.pt`（[dual_val_eval.json](../outputs/experiments/joint_1216/yolov8m_v8_reviewer/dual_val_eval.json)）

| 模型权重 | `surface_val @640` mAP50 | `surface_val @640` PR AP50 / AP@30 | `surface_val @640` P / R | `aerial_val @640` mAP50 / R | `aerial_val @768` mAP50 / R |
| --- | ---: | ---: | ---: | ---: | ---: |
| `best_o2m.pt` (主检测器) | **0.6118** | **0.6200 / 0.7921** | 0.6195 / 0.6462 | 0.8442 / 0.8738 | **0.8552 / 0.8878** |
| `yolov8m_v8_reviewer` (复核器) | 0.5639 | **0.6032 / 0.7753** | 0.6064 / 0.6012 | **0.8504 / 0.8835** | 0.8390 / 0.8792 |

---

## 二、Layer 2：根因修复与多尺度 3D 视频表征行为识别

### 1. 关键缺陷定位与修复
1. **修复 `--no-perturb` 逐帧头未训练与 `< 1.0` 温度锐化**（[`scripts/train_paired_motion.py`](../scripts/train_paired_motion.py)）：此前 `--no-perturb` 分支丢弃 `frame_logits` 且未做因果前缀截断，导致 `latest` 分支输出近似随机，并将 `calibrate_group_temperature_and_bias` 温度钳位至 `[1.0, 4.0]`。新增回归单测 `test_train_motion_net_no_perturb_trains_frame_head_and_clamps_temp`。
2. **清除 `auto_drill_active` 标签污染与灰度光流物理上限**：审计证实自动提议标签 `auto_drill_active` 按高光流筛选正例，导致特征符号与真实俯卧溺水/远距漂浮相反；同时在 48×48 灰度 Farneback 光流下，60m 溺水漂浮（`test [03]`）与桨板滑行（`test [04]`）物理不可分。
3. **集成多尺度 3D 时空视频骨干 `swin3d_r2p1d_ms_v1`（2048 维）**：新增 [`src/drone_rescue/temporal/video_clip.py`](../src/drone_rescue/temporal/video_clip.py) 与 [`scripts/train_video_clip_head.py`](../scripts/train_video_clip_head.py)，串联冻结 Kinetics-400 预训练骨干 [`Swin3D-T(2.2x@160)` (768) + `Swin3D-T(1.65x@112)` (768) + `R2Plus1D-18(2.2x@112)` (512)]，配合微批显存保护（`chunk_size=8`）与成对边际排序损失，在无任何 `auto_drill_active` 样本的 **668 条零泄漏干净切片**（`136` 正 / `532` 负，含 `drills32`、`randhana/caitou` 外部溺水与正常游泳、`malta_swimming_sample` 泳池正常游泳、以及 22 段无泄漏 DVIDS 视频挖掘的船员与非人误报困难负例；校验 **48 个历史评估/盲测/743305 分组零重叠**）上训练最终分类头 `heads/{surface,aerial}_video_ms.pth`。

### 2. 严格 5 折分组留出 OOF 结果

| 时序模型方案 | 特征配置 | `surface` bAcc / AUC | `aerial` bAcc / AUC | `overall` bAcc / AUC | 记录文件 |
| --- | --- | ---: | ---: | ---: | --- |
| `WaterMotionStdKinTCN` (纯运动学) | `local_flow_v1` (32d) | 0.7706 / 0.8233 | 0.8011 / 0.8661 | 0.7988 / 0.8530 | [oof_layer2_tcn_v6.json](../outputs/experiments/joint_1216/oof_layer2_tcn_v6.json) |
| **`VideoClipClassifier` (`swin3d_r2p1d_ms_v1`)** | **2048d 冻结视频表征** | **0.7701 / 0.8876** | **0.8441 / 0.8432** | **0.7969 / 0.8747** | [oof_layer2_combined.json](../outputs/experiments/joint_1216/oof_layer2_combined.json) |

---

## 三、Layer 3：端到端直推（含 COCO 船只排除）与 `val` 策略校准

在 [`src/drone_rescue/inference/joint.py`](../src/drone_rescue/inference/joint.py) 与 [`scripts/run_frozen_cooperation.py`](../scripts/run_frozen_cooperation.py) 中打通 `swin3d_r2p1d_ms_v1` 与可选 COCO 船载人员排除门控（`vessel_weights: weights/pretrained/yolo26m.pt`, classes `(4, 8, 37)`, `vessel_overlap=0.45`），并扩展 [`scripts/calibrate_graded.py`](../scripts/calibrate_graded.py) 的 `credit`（含 `2`）及 `raised_confirm` 搜索网格，基于配置文件 `outputs/experiments/joint_1216/cooperative_v1216_video.json` 完成 23 段诊断片全链路 GPU 直接推理（`outputs/experiments/joint_1216/diag_graded_video.json`）及仅 `val` 策略校准（`outputs/experiments/joint_1216/calibrated_video/replay.json`，共 2,940 次开发集试算）：

- **选定 `val` 校准策略**：`suspect=0.82, verified_suspect=0.55, votes=2, confirm=0.92, credit=5, fast=4, raised_confirm=0.65, raised_votes=3`。

| 版本 / 方案 | `val` 黄 (命中 / 误报) | `val` 红 (命中 / 误报 / fpm) | `test` 黄 (命中 / 误报) | `test` 红 (命中 / 误报 / fpm) |
| --- | ---: | ---: | ---: | ---: |
| 12/12 冻结严格基线 | — | — | 2/4 (7) | 1/4 (0) |
| 12/14 双检测器候选 (`combined`) | 4/5 (11) | 1/5 (0) | 2/4 (4) | 1/4 (0) |
| 12/15 单检测器消融 (`arm_b_t1_s42_roi3`) | 3/5 (9) | 2/5 (0) | 1/4 (2) | 0/4 (0) |
| **12/16 `swin3d_r2p1d_ms_v1` + 船载过滤 (`calibrated_video`)** | **3/5 (9)** | **2/5 (0 / 0.00/m)** | **3/4 (24)** | **3/4 (1 / 0.69/m)** |

- **逐事件命中归因**：
  - `test` 红警命中 `[0, 1, 2]`（`954300` 两段艇上救援分别延迟 `0.55s`、`0.30s` 确认；60m 航拍 `mobdrone:publisher_test_day` 延迟 `0.80s` 确认；`dillard_san_francisco_bay_2023` 未及触发红警），全测试集红警误报仅 `1` 次（`0.6904/min ≤ 1.0/min`）。
  - `val` 红警命中 `[1, 2]`（`s3t_pool_series` `[01], [04]`），黄警额外命中 `[0]`（`s3t_pool_series [00]`）；而俯卧被动漂浮 `val [05]` 与急流场景 `val [06]` 受限于训练集缺乏急流/俯卧无挣扎长时序正例，未能突破开发集 `0` 红警误报约束下的确认阈值，仍是 `val` 召回达标 `≥ 75%` 的核心阻断点。

---

## 四、4 段直推一致性校验与双仓库全量单测

1. **4 段基准直接推理与缓存回放一致性**（[`check_manifest.json`](../outputs/experiments/joint_1214/check_manifest.json)，`cuda:0`，`review_scale=3`）：
   - 4 段总计 584 条观测（244 + 174 + 126 + 40）直接推理耗时 **`60.30s`**；与缓存窗回放 `rescore` 对比：**`max_diff = 0.0`**、**`events_equal = true`**（结果保存于 [parity.json](../outputs/experiments/joint_1216/parity.json)）。
2. **双仓库全量回归测试**：
   - `drone-rescue-rewrite`（`..\drone-rescue-detection\.venv\Scripts\python.exe -m pytest -q`）：**`296 passed in 20.96s`**（含 [`tests/test_rescue_upgrade.py`](../tests/test_rescue_upgrade.py) 新增 `VideoClipClassifier`、`crop_square_rgb` 与 `filter_vessel_verified` 单测）。
   - `drone-rescue-detection`（`.venv\Scripts\python.exe -m pytest -q`）：**`239 passed in 25.03s`**。
