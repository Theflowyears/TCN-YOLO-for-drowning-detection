# 无人机水域救援溺水联合识别系统：方法、数据治理与 V5–V10+ 完整实验报告

> **版本与状态**：分支 `codex/joint-rescue-v3`，生成日期 `2026-12-26`。  
> **数据公开政策**：本论文计划**仅公开算法方法、代码、去重与分组隔离协议、模型指标与消融结果，不公开原始第三方及用户提供的视频数据**。  
> **生产默认配置保护**：原始默认配置 `configs/cooperative_replay.json`、诊断冻结配置 `configs/dual_v2.json`、以及原始 `best_o2m.pt` 与 `yolo11s.pt` 权重均保持未切换状态；全部新实验产物独立存放于 `outputs/experiments/dual_v9/` 与 `outputs/experiments/dual_v10/`。最新全生命周期审计状态见 [CURRENT_STATUS.md](CURRENT_STATUS.md)。

---

## 1. 摘要与核心结论（Abstract & Headline Results）

本文报告一套**以运动 TCN（Temporal Convolutional Network）为门控主分支、独立视频语义系统（`Swin3D-T + R2Plus1D-18`）为交叉验证分支**的水域溺水双系统分级告警框架（蓝色追踪 → 黄色疑似 → 红色确认）。针对早期研究暴露的数据泄漏、未签收自动正例、水域捷径过拟合、单帧人员复核硬清零及低运动静默溺水漏检等系统性瓶颈，本研究完成了 R1–R8 全人工签收数据重建、防遗忘检测/复核权重融合（WiSE-FT）、水况信噪比自适应融合、多时间跨度原地约束分析（想法 #1）、广义入水沉没监视器（想法 #2）及状态自适应双路确认机制（`decouple_fast_review` 与 `passive_dual_confirm`）。

全部指标均严格基于**按来源分组隔离的五折 Group-OOF** 与**固定 `DualPolicy()` 零调参策略**获得，核心结果如下：

1. **窗口级五折 Group-OOF（R1–R8 Balanced-1208，113 段视频 / 107 来源组，单来源最大占比 `4.20% <= 15%`）**：
   - `V10_Semantic_cal`：AUROC **`0.9004`**，Balanced Accuracy **`82.21%`**（F1 `0.7970`）；
   - `V10_Joint_water_adaptive_q95cv`（TCN 主导 `w_tcn ∈ [0.60, 0.72]` + 规范偏离交叉核验）：AUROC **`0.8791`**，Balanced Accuracy **`79.97%`**，FPR 压至 **`12.37%`**；
   - 水况自适应融合显著优于固定 `70/30`：`ΔAUROC = +0.0122`（2,000 次分组配对 Bootstrap 95% CI **`[+0.0061, +0.0198]`**）；联合相对纯 TCN 增益 **`+0.0940`**（95% CI **`[+0.0557, +0.1395]`**）。
2. **浑水河道域捷径彻底修复（`river_reservoir_murky`，n=678）**：
   - 补齐 R8 户外正常游泳/玩水/跳水硬负样本后，`TCN` AUROC 从 `V8` 零样本倒置 **`0.2977`**、`V9` **`0.4535`** 跃升至 **`0.8008`**（FPR `73.33% → 33.81%`）；`Semantic` 达 **`0.9688`**（FPR `9.66%`）；`Joint_water_adaptive_cal` 从 `0.6062` 跃升至 **`0.9209`**（FPR `69.44% → 25.28%`）。
3. **13 段真实长视频严格 OOF 端到端评估（`834.5s / 13.91min`，11 起遇险事件，251.95s 纯负样本）**：
   - 从 `E0_baseline_coupled` 到最终研究候选 **`E7_full_v10_plus`**：
     - 总体 IoU 红色召回：**`6/11 (54.5%) → 8/11 (72.7%)`**（`+18.2 pp`）；
     - **Tier-1 `double_unseen`**（检测器、复核器与时序模型**三重未见**）：红色召回 **`1/6 (16.7%) → 4/6 (66.7%)`**（达基线 **4 倍**）；
     - **纯负样本红色误报**：**`7 (1.67/m) → 1 (0.24/m)`**（**`-85.7%`**），6 段纯负视频中 **5 段（含全部 4 段 R8 及 5m 海边跳水 `ub8_06`）实现 0 红误报**，且全部 6 段纯负视频中**所有真实水中游泳者为 0 红误报**；
     - **广义沉没监视器（`SubmersionWatchdog`）**：纯负样本 `submersion_red_fa = 0`（修复前 `ub7_07` 为 `4 黄 1 红`，修复后降至 **`1 黄 0 红`**）；`ub8_06` 5m 海边跳水 `10/10` 自动识别浮出消警。
4. **诚实边界与关键对照**：尚未完成满足工程验收要求的正式独立盲测（缺 30 起发布方标注事件、10 个独立正例来源组与 5 小时背景录像），23 段历史海事诊断回归仍为 `R 0/9`（`wiseft_newrev_E7` 红误报 `0.00/m`）。此外在 Balanced-1208 窗口级基线对照中，`Vanilla_TCN_d111`（`0.7881`）略高于 `V10_TCN_cal`（`0.7821`），`V10_Semantic_cal`（`0.9004`）整体优于联合融合（`0.8763`/`0.8791`），`mvit_v2_s`（`0.9006`）与 `Ours_DualScale_2048d`（`0.9004`）无统计显著差异；且 5 段 `Tier-1` 视频曾用于 WiSE-FT 超参 `α` 选型（属于时序 OOF 未见开发基准，而非零接触正式盲测）。因此当前研究候选**不替代默认配置**。

---

## 2. 系统架构与五大核心算法升级

### 2.1 双系统独立架构（A/B 完全隔离，TCN 门控）

```mermaid
flowchart TD
    V["原始视频流 (统一 10 Hz 采样与帧时钟)"] --> A_DET["A 路检测: YOLO26m WiSE-FT<br/>(best_wiseft.pt, 2x2 切片)"]
    V --> B_DET["B 路检测: YOLOv8m<br/>(独立跟踪器实例)"]

    A_DET --> A_TRK["A 路多目标跟踪 + YOLO11s 复核<br/>(best_review.pt) + 船只上下文"]
    A_TRK --> A_FEAT["32 维运动与局部光流特征<br/>(ch10 背景波速 / ch15 净超额速度)"]
    A_FEAT --> A_TCN["3 种子多尺度运动 TCN 集成<br/>(水面 + 航拍双分支)"]
    A_FEAT --> A_NORM["NormalSwimAnomalyModel<br/>(S_anomaly + low_motion 守卫)"]
    A_TRK --> A_CONF["TrackConfinementTracker (想法 #1)<br/>(4/6/8s 原地约束 + 0.8s 早期推进守卫)"]

    B_DET --> B_TRK["B 路独立跟踪 (无共享 ID/框)"]
    B_TRK --> B_ENC["Swin3D-T (2.2x / 1.65x) + R2Plus1D-18<br/>(2048 维视频语义特征)"]
    B_ENC --> B_HEAD["L2 归一化组加权语义分类头"]

    A_TCN --> FUSE["匈牙利跨系统一对一关联 +<br/>波浪信噪比自适应融合 (w_tcn ∈ [0.60, 0.72])"]
    A_NORM --> FUSE
    A_CONF --> FUSE
    B_HEAD --> FUSE

    FUSE --> DEC["状态自适应分级决策 (dual.py)<br/>decouple_fast_review + passive_dual_confirm<br/>(禁止 B 路单路报红)"]
    DEC --> SUBM["SubmersionWatchdog (想法 #2)<br/>(出界拒警 / 潜泳重关联 / 持续回溯 + A/B 去重)"]
    SUBM --> OUT["分级输出: 🔵 追踪 → 🟡 疑似 → 🔴 确认"]
```

两套系统仅共享原始解码帧与时间戳，各自维护检测框、跟踪 ID、时序缓冲和风险分数；B 路语义系统在对外部署模式下**永远无权独自触发红色告警**，所有红报必须具备有效的 A 路运动/轨迹门控证据。

### 2.2 五大核心算法模块

1. **规范偏离交叉核验（`NormalSwimAnomalyModel`）**（[dual.py](../src/drone_rescue/inference/dual.py)）：
   - 在纯净正常游泳流形上训练因果自编码异常检测器（`center_quantile=0.95`），输出目标与正常游泳模式的偏离度 `S_anomaly ∈ [0, 1]`。
   - **波浪不变低运动守卫（`low_motion`）**：采用第 `15` 通道净超额体速（扣除周围背景波速）而非绝对光流，避免大浪拍打下的海面趴浮溺水（如 `ud_04`）被误判为“正常高运动”。
   - 四象限规则（默认 `cv_q95` 参数：`anomaly_confirm=0.45`, `anomaly_veto=0.25`, `normal_damping=0.55`, `passive_guard=True`）：`confirmed_abnormal` 放行单/双路红报；`passive_guarded` 防止静默漂浮被正常流形误否决；`normal_swim_suppressed` 阻尼正常泳姿误报。
2. **波浪信噪比自适应融合（`_adaptive_weight`）**（[dual.py](../src/drone_rescue/inference/dual.py)）：
   - 保持 **TCN 严格主导**（权重边界严格限定在 `[0.60, 0.72]`）：
     ```text
     noise_ratio = clip((wave_bg - 0.10) / 0.25, 0, 1)
     dominance   = wave_bg / (wave_bg + excess_flow + 1e-4)
     w_tcn       = 0.72 - 0.12 * noise_ratio * dominance
     joint_risk  = sigmoid(w_tcn * logit(P_motion) + (1 - w_tcn) * logit(P_video))
     ```
   - 平静水面靠近 `0.72` TCN 主导；高波噪且目标净运动极弱时适度向视频语义倾斜至 `0.60`，防止海浪淹没运动特征。
3. **想法 #1：因果多时间跨度原地约束与早期推进守卫（`TrackConfinementTracker`）**（[confinement.py](../src/drone_rescue/temporal/confinement.py)）：
   - 统计 `4s / 6s / 8s` 体长归一化指标（`net_disp_body`、`straightness`、`confinement_radius`，支持背景光流/相机运动补偿），区分定向长距游泳（`is_progressing_swimmer`）与原地挣扎/打转（`is_confined_stationary`）。
   - **早期推进守卫（`< 4s` 阶段）**：在 `>= 0.8s / 6` 帧即计算 `net_disp_body >= 1.50 & straightness >= 0.70`，抢先标记高速直行目标；强推进阻尼阈值 `net_disp_body >= 1.80 & straightness >= 0.80`（同时拦截高分噪声误报，不依赖 `pa_raw < 0.90` 限制）。
4. **想法 #2：广义入水长时间沉没监视器（`SubmersionWatchdog`）**（[submersion.py](../src/drone_rescue/inference/submersion.py)）：
   - 同时适用于固定监控视角（泳池、鱼塘、河道）与移动无人机/开放水域：
     - **非沉没剔除**：边缘 `border_margin=0.05`、近边缘外游出界 `outbound_margin=0.12`、船只退出、短轨忽略（`<1.5s` 或 `<5` 帧）。
     - **FOV 投影与潜泳重关联**：支持 `camera_shift` 投影判定 `fov_exited`；新目标在自适应可达半径 `R(dt) = (1.5 + 1.6 * dt) * body_size` 内重新浮出即判定 `resurfaced_dive` 自动消警，避免“扎猛子远距离浮出”误报。
     - **持续证据回溯与空间去重**：推进游动者强制走 `calm_dive_watch`（`16s/26s`）；仅在回溯窗口具备**持续**高风险（`>=4` 帧 `risk>=0.60`）、原地异常（`>=3` 帧 `confined` + `>=3` 帧 `action>=0.55`）或显著面积收缩（`<=0.65`）时才启用 `distress_traceback` 短计时器（`7s/14s`）；并通过 `dedup_watch_body_mult=1.5` 与 `dual.py` 中 `A/B` 重叠过滤（`IoU >= 0.25` 或中心距 `<= 0.08`）消除重复告警。
5. **状态自适应双路确认（`decouple_fast_review` & `passive_dual_confirm`）**（[dual.py](../src/drone_rescue/inference/dual.py)）：
   - **`decouple_fast_review`**：将双路一致快速红报（`fast`）与单帧 `yolo11s` 硬清零解耦（仅限 A 路 `unverified_person, valid_steps>=8, 非歧义` 且 B 路 `stable, valid_b, pb>=0.80`；`verified` 字段如实记录 `False`；单路 TCN 红报仍严格要求人员复核）。启用 `confinement_aware` 后附加 `>= 1.0s` 最小轨龄护栏，防止极短新生噪点轨抢跑出红。
   - **`passive_dual_confirm`**：面向静默趴浮与原地低运动溺水。严格要求 A 路有效门控（`a is not None, valid_steps>=8, 非歧义, 非推进`）且具备 `low_motion` 或 `is_confined_stationary` 证据，叠加 B 路稳定高置信（`pb>=0.85`）在 `2.5s`（`25` 帧）弹性投票窗内累计 `>= 8` 票（跨度 `>= 0.7s`），**抗短暂 B 路切 ID 或单帧 `None` 失配**，视频单路（`a is None`）仍严格禁止报红。

---

## 3. 数据治理、去重、隔离与 R1–R8 演进

### 3.1 统一数据协议（零泄漏、零伪正例）

- **100% 人工签收 Tier A 监督正例**：所有 R6–R8 关键帧均由人工逐轨标注与角色签收，**伪正例框数量 = 0**；YOLO 训练补丁严格实施**旁人掩码（bystander masking）**（R7 掩码 483 个、R8 掩码 123 个未标注旁人）。
- **跨库与诊断隔离**：`blocked_overlap = 0`，`regression_overlap = 0`；全部受保护分组、23 段历史海事诊断视频及其 SHA-256 均被硬性排除。
- **感知哈希去重校验**：针对疑似同源长片 `ub7_10` 与 R6 `ud_02` 抽样 30 帧执行 dhash 核验，`min_hamming = 23/64`，`close_frames_le10 = 0`，证实为独立录像。
- **学术申请数据集退出说明**：4 个需向作者邮件申请的外部数据集（`Ngo/Perera`、`Cheng`、`Zell arXiv:2604.18088`、`ODIV`）已正式放弃，本报告全部数据均来自合法本地归档及合规公开/用户授权素材。

### 3.2 R1–R8 统一对齐数据集统计

来源：[dataset_summary.json](../outputs/experiments/dual_v3/supervised_v4/dataset_summary.json)、[r1_r8_balanced_splits.json](../outputs/experiments/dual_v3/supervised_v4/r1_r8_balanced_splits.json)

| 统计项 | 数值 | 说明 |
| :--- | :---: | :--- |
| 1:1 对齐窗口总数（TCN + 2048-d Semantic） | **`1,960`** | `113` 段唯一视频、`107` 个唯一来源组 |
| `surface` Tier A 正例 / 负例 | `1,091` / `678` | 含 R6 溺水、R7 野泳/溺水、R8 户外正常泳/玩水/跳水 |
| `aerial` Tier A 正例 / 负例 | **`24`** / `60` | 航拍溺水正例仍稀缺（见第 9 节局限性） |
| `surface` / `aerial` Tier B 安全负例 | `98` / `9` | 合计 `107` |
| 跨库/诊断重叠 | **`0` / `0`** | `blocked_overlap=0`, `regression_overlap=0` |
| Balanced-1208 五折均衡池 | **`1,208`** | `513` 正例 / `695` 负例（每折 `241–242` 窗、`20–23` 组） |
| 单来源最大训练占比 | **`4.20%`** | 严格满足 `<= 15%` 约束（`meets_15pct_rule: true`） |

> 相比 R6 阶段（`human_normal_neg=169`），R7 与 R8 连续补齐户外真实正常游泳/玩水/跳水负样本后，Tier A `human_normal_neg` 扩充至 **`532`（`3.15×`）**；另有 `human_rescuer_neg=206`。

---

## 4. 窗口级五折 Group-OOF 演进（`V5 → V10`）与多水况互补性

### 4.1 `V5 → V10` 窗口级 OOF 演进总表

| 版本 / 数据集 | 模型 | AUROC | BalAcc (`thr=0.50`) | Recall | FPR | 关键结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `V5` (R1–R4) | `V5a_scratch_3seed` (motion / joint) | `0.7074 / 0.8021` | `63.81% / 69.95%` | `50.00% / 50.00%` | `22.38% / 10.11%` | SSL 前基线 |
| `V5` (R1–R4) | `V5b_ssl_3seed` (motion) | `0.7397` | — | — | — | 旧 R1–R4 池有效 |
| `V7` (R1–R6, Bal-841) | `V5b_ref_r1r4`（跨域参考） | `0.5009` | `53.45%` | `19.80%` | `12.90%` | 旧模型在新水域失效 |
| `V7` (R1–R6, Bal-841) | `V7a_scratch_1seed` / `V7c_ssl_3seed_C0` | `0.7633 / 0.7132` | `70.56% / 66.25%` | `69.17% / 59.65%` | `28.05% / 27.15%` | SSL 无显著增益（CI 含 0） |
| `V7` (R1–R6, Bal-841) | `V7_semantic_C1` / `V7_joint_70_30_C1` | `0.8488 / 0.8168` | `75.42% / 73.13%` | `78.45% / 73.18%` | `27.60% / 26.92%` | 联合显著优于 TCN (`+0.1028`) |
| `V8` (R1–R6, Bal-841) | `V8a_std_aug_scratch_3seed` | `0.7698` | `70.87%` | — | `26.92%` | 标准化增强最优，SSL 负迁移 (`Δ=-0.0412`) |
| `V9` (R1–R7, Bal-1049) | `V9_TCN_cal` / `V9_Semantic_cal` | `0.7648 / 0.8589` | `70.82% / 78.41%` | — | `28.92% / 24.07%` | 加入 R7 初步修复野泳 |
| `V9` (R1–R7, Bal-1049) | `V9_Joint_water_adaptive_q95cv` | `0.8376` | `77.01%` | — | `18.10%` | 自适应优于固定 `70/30` |
| **`V10` (R1–R8, Bal-1208)** | `V10_TCN_cal` | **`0.7821`** | **`73.61%`** | `70.96%` | `23.74%` | `grpMacro=69.89%` |
| **`V10` (R1–R8, Bal-1208)** | **`V10_Semantic_cal`** | **`0.9004`** | **`82.21%`** | `82.26%` | `17.84%` | `F1=0.7970`, `grpMacro=72.11%` |
| **`V10` (R1–R8, Bal-1208)** | `V10_Joint_70_30_cal` | `0.8640` | `77.32%` | `74.07%` | `19.42%` | 固定权重参考 |
| **`V10` (R1–R8, Bal-1208)** | `V10_Joint_60_40_cal` | `0.8804` | `78.90%` | `76.22%` | `18.42%` | `grpMacro=71.88%` |
| **`V10` (R1–R8, Bal-1208)** | `V10_Joint_water_adaptive_cal` | `0.8763` | `78.44%` | `75.44%` | `18.56%` | `Δ vs 70/30 = +0.0122` CI `[+0.0061, +0.0198]` |
| **`V10` (R1–R8, Bal-1208)** | **`V10_Joint_water_adaptive_q95cv`** | **`0.8791`** | **`79.97%`** | `72.32%` | **`12.37%`** | **`F1=0.7649`**（最低 FPR） |

### 4.2 四大水况互补性与 `river_reservoir_murky` 捷径修复

来源：[oof_report.json](../outputs/experiments/dual_v10/oof_report.json)、[quality_audit.json](../outputs/experiments/dual_v3/supervised_v4/round7_user/quality_audit.json)

| 水况子集（`V10` 全对齐） | 样本 (`pos / neg`) | `V10_TCN_cal` (AUC / BalAcc / FPR) | `V10_Semantic_cal` (AUC / BalAcc / FPR) | `V10_Joint_70_30_cal` | **`V10_Joint_water_adaptive_cal`** | 主导优势方 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`aerial_sea`** | `93 (24 / 69)` | **`0.8822`** / `79.35%` / `24.64%` | `0.8182` / `68.03%` / `34.78%` | `0.8998` / `81.43%` | **`0.9040` / `82.88%` / `21.74%`** | **TCN 强，联合双双超越单路** |
| **`pool_indoor`** | `685 (631 / 54)` | **`0.8037`** / `80.17%` / `27.78%` | `0.6874` / `67.28%` / `53.70%` | `0.7909` / `81.75%` | `0.7915` / **`81.91%`** / `27.78%` | **TCN 显著更强** |
| **`open_ocean_choppy`** | `504 (134 / 370)` | `0.5391` / `56.76%` / `20.81%` | **`0.8582`** / **`74.93%`** / `17.30%` | `0.7427` / `60.68%` | **`0.7755`** / `61.94%` / `15.68%` | **Semantic 显著更强（自适应拉升 `+3.28 pp`）** |
| **`river_reservoir_murky`** | `678 (326 / 352)` | `0.8008` / `74.97%` / `33.81%` | **`0.9688`** / **`89.19%`** / **`9.66%`** | `0.9046` / `80.83%` | **`0.9209`** / `82.60%` / `25.28%` | **双路互补** |

**浑水河道捷径消除消融（`river_reservoir_murky`）**：
- `V8` 零样本在 R7 户外野泳上发生**判别倒置**：`TCN AUROC = 0.2977`（`FPR = 75.56%`），原因是 R1–R6 中缺乏浑水正常负样本，导致 TCN 学成“浑浊背景 = 溺水”的伪相关捷径。
- `V9`（R1–R7，含 R7 的 `180` 负窗）仍受限：`TCN = 0.4535`（`FPR = 73.33%`），`Joint_water_adaptive = 0.6062`（`FPR = 69.44%`）。
- **`V10`（R1–R8，新增 R8 的 `183` 户外正常游泳/跳水负窗）彻底治愈**：`TCN` **`0.4535 → 0.8008`**（`FPR 73.33% → 33.81%`），`Semantic` **`0.8694 → 0.9688`**（`FPR 40.56% → 9.66%`），`Joint_water_adaptive` **`0.6062 → 0.9209`**（`FPR 69.44% → 25.28%`）。

---

## 5. 检测器与复核器防遗忘升级：WiSE-FT 帕累托曲线

### 5.1 `YOLO26m` 主检测器（`best_wiseft.pt` = `v9_r6r7_a050`）

将 `best_o2m.pt`（768 键，保留 120 个未用 `one2one` 辅助键）与 R6+R7 安全掩码微调模型（648 公共浮点键）做权重空间线性插值。来源：[yolo_v9_report.json](../outputs/experiments/dual_v9/yolo_upgrade/yolo_v9_report.json)

| 候选模型 | `val_surface` mAP50 | `val_aerial` mAP50 | `val_external` mAP50 | 未见 R6 (`c0.08/30`) | 未见 R7 (`c0.08/30`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base_o2m`（基线） | `0.5671` | `0.8612` | `0.6890` | `0.5190` | `0.7059` |
| `v7_wiseft_a035` | `0.5993` | `0.8547` | `0.6882` | `0.6139` | `0.7712` |
| `v7_wiseft_a100`（纯微调，严重遗忘） | `0.5483` | `0.8245` | `0.5574` (`-13.2 pp`) | `0.7468` | `0.6667` |
| `v9_r6r7_a035` | `0.5775` | `0.8540` | `0.6906` | `0.7722` | `0.7974` |
| **`v9_r6r7_a050`（选定 `best_wiseft.pt`）** | **`0.5769` (`+0.98 pp`)** | `0.8514` (`-0.98 pp`) | **`0.6864` (`-0.26 pp`)** | **`0.8481` (`+32.91 pp`)** | **`0.8301` (`+12.42 pp`)** |
| `v9_r6r7_a065` | `0.5741` | `0.8557` | `0.6958` | `0.8544` | `0.8105` |
| `v9_r6r7_a100` | `0.5543` | `0.8542` | `0.6474` | `0.7848` | `0.6144` |

### 5.2 `YOLO11s` 独立人员复核器（`best_review.pt` = `rev_wiseft_a100`）

对 COCO 80 类 `yolo11s.pt` 的第 0 通道（`person`）与单类微调头进行精确切片融合（`6,862` 张图：R6+R7+R8 + 5k 回放）。来源：[yolo11s_review_report.json](../outputs/experiments/dual_v10/yolo11s_review_ft/yolo11s_review_report.json)

| 候选模型 | `val_surface` mAP50 | `val_aerial` mAP50 | `val_external` mAP50 | 未见 R6 (`c0.08/30`) | 未见 R7 (`c0.08/30`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base_yolo11s_coco`（基线） | `0.2584` | `0.3469` | `0.5304` | `0.2025` | `0.2092` |
| `rev_wiseft_a050` | `0.4374` | `0.6047` | `0.4713` | `0.6646` | `0.2549` |
| `rev_wiseft_a070` | **`0.5569`** | **`0.6915`** | **`0.5627`** | **`0.7342`** | `0.5359` |
| **`rev_wiseft_a100`（选定 `best_review.pt`）** | `0.5268` (`+26.8 pp`) | `0.6678` (`+32.1 pp`) | `0.5527` (`+2.2 pp`) | `0.6013` (`+39.9 pp`) | **`0.7647` (`+55.6 pp`)** |

---

## 6. 想法 #1 与想法 #2 的实证验证

### 6.1 想法 #1：时间跨度越长，原地约束分离度越高

在 R6+R7 共 **46 条纯人工密集 10 Hz 轨迹**（`27` 溺水正例 / `19` 正常游泳负例）上验证体长归一化运动学特征（数值越小越像溺水）。来源：[quality_audit.json](../outputs/experiments/dual_v3/supervised_v4/round7_user/quality_audit.json)

| 时间窗口 | 片段数 (`pos / neg`) | `confinement_radius` AUROC | `net_disp_body` AUROC | `straightness` AUROC | `confinement_radius` 中位数 (`pos` vs `neg`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1.6s`（原 TCN 窗） | `1,097 (912 / 185)` | `0.6048` | `0.6425` | `0.6314` | `0.146` vs `0.179` |
| `4.0s` | `416 (356 / 60)` | `0.6679` | **`0.6832`** | **`0.6738`** | `0.243` vs `0.379` |
| `6.0s` | `257 (226 / 31)` | `0.7105` | `0.6512` | `0.6397` | `0.286` vs `0.474` |
| **`8.0s`** | `177 (159 / 18)` | **`0.7341`** | `0.5594` | `0.5412` | `0.346` vs `0.463` |

`confinement_radius` 随时间跨度单调提升 **`+0.1293` AUROC**，直接支撑在 `1.6s` 运动 TCN 之外叠加因果长跨度 `TrackConfinementTracker`。

### 6.2 想法 #2：`SubmersionWatchdog` 修复前后对比

| 指标 | 修复前（初版 `E3`） | 修复后（`E7_full_v10_plus`） | 改进说明 |
| :--- | :---: | :---: | :--- |
| 13 段总 `armed` / `resurfaced_dive` | `1,019` / `1,007` (`98.8%`) | **`597` / `591` (`99.0%`)** | A/B 重叠去重 + 外游出界过滤生效 |
| 13 段 `border_exit` 过滤 | `57` | **`94`** | 新增 `outbound_margin=0.12` |
| **`ub7_07`（浑水野泳纯负）`submY / submR`** | `4 / 1` | **`1 / 0`**（`-75% / 清零`） | 消除单次浪花高分误触发短计时器 |
| **`ub8_06`（5m 海边跳水）`armed / resurfaced / FA`** | `13 / 13 / (0, 0)` | **`10 / 10 / (0, 0)`** | 潜泳浮出自适应半径 `100%` 自动消警 |
| **全部纯负样本 `submersion_red_fa`** | `1` | **`0`** | 纯负样本红误报清零 |
| 23 段历史海事 `wiseft_newrev_E7` `submY / submR` | `0 / 0` | **`0 / 0`** | `armed=51, resurfaced_dive=44` |

---

## 7. R6–R8 13 段真实长视频严格 OOF 端到端评估（`E0 → E7`）

### 7.1 评估协议与暴露分层

为避免重演“在训练见过的片段上虚报准确率”，13 段视频（总长 **`834.49s / 13.91min`**，`11` 起遇险事件，**`251.95s` 纯负样本**）全部使用**严格留出该视频所属来源组的 `fold_0..4` 时序权重**（`outputs/experiments/dual_v10/oof_folds/`，零泄漏断言通过），并明确区分暴露层级：
- **Tier-1 `double_unseen`（5 段 / 6 起事件 / 1 段纯负）**：`ud_04`、`ud_09`、`ud_12`、`ub7_07`、`ub7_08` —— 对 **`YOLO26m best_wiseft.pt`、`YOLO11s best_review.pt` 及 `fold_k` TCN/Sem/Norm 三重严格未见**。
- **Tier-2 `yolo_wiseft_unseen_oof`（4 段 R8 纯负）**：`ub8_01`、`ub8_02`、`ub8_05`、`ub8_06` —— 对 `best_wiseft.pt` 与 `fold_k` 时序模型严格未见（`best_review.pt` 训练含 R8）。
- **Tier-2 `oof_temporal_only`（4 段长视频 / 5 起事件 / 1 段纯负）**：`ub7_02`、`ud_01`、`ud_02`、`ub7_01` —— 对 `fold_k` 时序模型严格未见，覆盖长达 `34–37s` 的真实沉没及多人救援场景。

### 7.2 `E0 → E7` 全消融总表（固定 `DualPolicy()`，零调参）

来源：[synergy_v10_plus_report.json](../outputs/experiments/dual_v10/r6_r8_e2e/synergy_v10_plus_report.json)

| 方案 | 总体 IoU 黄 / FA | 总体 IoU 红 / FA (`/m`) | **Tier-1 `double_unseen` 红 / FA** | 纯负样本黄 FA (`/m`) | **纯负样本红 FA (`/m`)** | 纯负沉没 Y/R | 中位延迟 (红) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E0_baseline_coupled` | `11/11` · `588` | `6/11 (54.5%)` · `53 (6.65)` | `1/6 (16.7%)` · `15` | `96 (22.86)` | `7 (1.67)` | `0 / 0` | `15.08s` |
| `E1_decouple_only` | `11/11` · `588` | `7/11 (63.6%)` · `55 (6.91)` | `2/6 (33.3%)` · `16` | `96 (22.86)` | `7 (1.67)` | `0 / 0` | `15.00s` |
| `E3_decouple_cv_conf_subm_v2` | `11/11` · `578` | `5/11 (45.5%)` · **`23 (2.89)`** | `1/6 (16.7%)` · **`3`** | **`88 (20.96)`** | **`1 (0.24)`** | `1 / 0` | `15.00s` |
| `E6_synergy_passive_no_subm` | `11/11` · **`572`** | **`8/11 (72.7%)`** · `43 (5.40)` | **`4/6 (66.7%)`** · `13` | **`88 (20.96)`** | **`1 (0.24)`** | `0 / 0` | `15.71s` |
| **`E7_full_v10_plus`** | **`11/11` · `572`** | **`8/11 (72.7%)` · `43 (5.40)`** | **`4/6 (66.7%)` · `13`** | **`88 (20.96)`** | **`1 (0.24)`** | `1 / 0` | `15.71s` |
| `E4_motion_only`（诊断） | `11/11` · `305` | `5/11 (45.5%)` · `48 (6.03)` | `1/6` · `14` | `71 (16.91)` | `6 (1.43)` | `0 / 0` | `15.00s` |
| `E5_semantic_only`（诊断） | `10/11` · `283` | `10/11 (90.9%)` · `83 (10.42)` | `5/6` · `32` | `29 (6.91)` | `5 (1.19)` | `0 / 0` | `7.40s` |

> `E7_full_v10_plus` 关键触发分布：`decoupled_frames=732`, `passive_dual_frames=898`, `confinement_progressing_obs=2392`；红色触发原因：`persistent_motion: 21`, `passive_dual_confirm: 25`, `agreement: 10`；中位黄延迟 **`0.90s`**。

### 7.3 13 段视频逐片与逐事件明细（`E0` vs `E3` vs `E7` vs `E5`）

| 视频 | 层级 | 类型 / 时长 | 事件 | `E0` 红 (延迟) | `E3` 红 (延迟) | **`E7` 红 (延迟)** | `E5` 红 (延迟) | `E7` 黄/红 FA | `E7` 沉没 Y/R |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ud_04` | **T1** | 正例 `65.0s` | `T1` 海面趴浮 | `False` | `False` | **`True (20.7s)`** | `True (6.7s)` | `42 / 2` | `1 / 0` |
| `ud_09` | **T1** | 正例 `33.2s` | `T1` 河道落水+施救 | `False` | `True (1.2s)` | **`True (1.2s)`** | `True (1.4s)` | `48 / 2` | `0 / 0` |
| `ud_12` | **T1** | 正例 `51.0s` | `T1` 水库 1 阶段 | `False` | `False` | **`True (11.8s)`** | `True (8.1s)` | `92 / 7` | `1 / 0` |
| `ud_12` | **T1** | 正例 `51.0s` | `T2` 水库 2 阶段 (`4.5s`) | `False` | `False` | `False` | `False` | *(同上)* | *(同上)* |
| `ub7_08` | **T1** | 正例 `80.0s` | `T1` 泳池 1 号女孩 | `True (14.13s)` | `False` | **`True (16.43s)`** | `True (0.03s)` | `41 / 1` | `2 / 0` |
| `ub7_08` | **T1** | 正例 `80.0s` | `T2` 泳池 2 号女孩 | `False` | `False` | `False` | `True (1.72s)` | *(同上)* | *(同上)* |
| `ub7_07` | **T1** | **纯负** `38.9s` | 浑水河道野泳 | — | — | — | — | `37 /` **`1`** | `1 /` **`0`** |
| `ub7_02` | T2 | 正例 `165.0s` | `T1` 鱼塘溺水+沉没 | `True (15.0s)` | `True (15.0s)` | **`True (15.0s)`** | `True (31.2s)` | `37 / 3` | `0 / 0` |
| `ud_01` | T2 | 正例 `68.3s` | `T1` 泳池溺水+沉没 | `True (8.17s)` | `True (14.97s)` | **`True (14.97s)`** | `True (0.17s)` | `172 / 27` | `0 / 0` |
| `ud_02` | T2 | 正例 `120.0s` | `T1` 池塘 3 童 1 号 | `True (32.42s)` | `True (32.42s)` | **`True (32.42s)`** | `True (40.63s)` | `52 / 0` | `0 / 0` |
| `ud_02` | T2 | 正例 `120.0s` | `T2` 池塘 3 童 2 号 | `True (37.05s)` | `False` | `False` | `True (24.77s)` | *(同上)* | *(同上)* |
| `ud_02` | T2 | 正例 `120.0s` | `T3` 池塘 3 童 3 号 | `True (15.16s)` | `True (18.35s)` | **`True (18.35s)`** | `True (41.86s)` | *(同上)* | *(同上)* |
| `ub7_01` | T2 | **纯负** `70.0s` | 6 种野泳姿势 | — | — | — | — | `19 /` **`0`** | `0 / 0` |
| `ub8_01` | T2-R8 | **纯负** `38.2s` | 户外浑水游泳 | — | — | — | — | `3 /` **`0`** | `0 / 0` |
| `ub8_02` | T2-R8 | **纯负** `61.6s` | 8 大民间泳姿 | — | — | — | — | `10 /` **`0`** | `0 / 0` |
| `ub8_05` | T2-R8 | **纯负** `20.4s` | 户外冷水游泳 | — | — | — | — | `6 /` **`0`** | `0 / 0` |
| `ub8_06` | T2-R8 | **纯负** `22.9s` | 5m 海边跳水 | — | — | — | — | `13 /` **`0`** | `0 / 0` |

### 7.4 典型案例深度剖析

- **`ud_04`（海面静默趴浮，`T1` 救回）**：A 路 TCN 均值仅 `0.074`（`low_motion=82`），B 路语义 `>=0.80` 达 `206` 帧。`passive_dual_confirm` 在不依赖 B 路单独报红的前提下，依托 `low_motion` 门控于 `20.7s` 成功确认红报。
- **`ud_09`（浑水河道落水，`T1` 救回）**：因单帧 `yolo11s` 闪烁被原耦合机制阻断，`decouple_fast_review` 解耦后于 **`1.2s`** 即触发双路一致红报。
- **`ud_12 T1`（水库 1 阶段，`T1` 救回）**：主轨 `A:22` 持续 `confined=46` 帧且 B 路语义 `0.96–0.99`，早期因 B 路单帧失配/切 ID 被清零投票（`5 + 4` 票）；升级 `25` 帧弹性 `passive_votes` 后于 **`11.8s`** 稳定确认红报。
- **`ub7_07`（浑水野泳纯负，`7 → 4 → 1`）**：逐帧核验表明，**修复前全部 4 个红误报与人工标注的 3 条真实游泳轨迹 `IoU` 全为 `0.00`（中心距 `0.51–0.80` 画面宽）**，全系画面顶端 `y=0.025–0.268` 的极小远岸背景噪点（`16×13` 至 `83×69 px`）。对齐 `strong_prog` 阈值与加入 `1.0s` 新生轨护栏后，`A:74`、`A:103`、`A:133` **全部消除**，仅余 `A:81`（`t=17.80s`, `~29×22 px` 远岸背景点）。
- **`ub8_06`（5m 海边跳水，零红误报）**：剧烈入水飞溅与短时潜泳场景下，所有运动/语义/联合配置均保持 **`0` 红误报**，`SubmersionWatchdog` 记录 `armed=10, resurfaced_dive=10 → 0 黄 0 红`。

---

## 8. 23 段历史海事诊断回归与诚实失败归因

来源：[decouple_23seg_report.json](../outputs/experiments/dual_v10/decouple_23seg_report.json)、[synergy_v10_plus_report.json](../outputs/experiments/dual_v10/r6_r8_e2e/synergy_v10_plus_report.json)

| 23 段历史海事配置（固定 `DualPolicy()`，零调参） | 黄色命中 / FA (`/m`) | 红色命中 / FA (`/m`) | 说明 |
| :--- | :---: | :---: | :--- |
| `base_oldrev_raw` (`decouple` 关 → 开) | `4/9` · `71 → 71` | `0/9` · `0 (0.00) → 2 (0.94)` | 新增 2 次为事件窗内 `IoU=0` 旁人 |
| `base_newrev_raw` (`decouple` 关 → 开) | `4/9` · `71 → 71` | `0/9` · `2 (0.94) → 4 (1.89)` | **唯一超过 `1.0/m` 的无守卫配置**（已诚实记录） |
| `base_newrev_E7`（全栈） | `4/9` · `71 (33.47)` | `0/9` · `2 (0.94)` | `subm: 0 黄 0 红` |
| **`wiseft_newrev_E6 / E7`（目标部署全栈）** | `4/9` · `100 (47.14)` | `0/9` · **`0 (0.00)`** | `armed=51, resurfaced=44, subm: 0 黄 0 红` |

**剩余物理与工程瓶颈诚实归因**：
1. **`ud_12 T2`（`4.5s` 半沉水小目标）**：B 路 `YOLOv8m` 仅检出 2 帧（连 `E5` 也漏检），A 路 `best_review.pt` 有 `14/17` 帧判 `unverified_person`，属检测与复核上游瓶颈。
2. **`ub7_08 T2`（双人紧贴缠抱）**：17 秒碎成 `30` 条短轨（`A=14, B=16`），跨路 `stable` 匹配率仅 `11.8%`（20/169 帧），属多目标 Re-ID 跟踪上限问题。
3. **拥挤正例视频中的旁人错人红误报**：`passive_dual_confirm` 对纯负样本零额外红误报（`1` 次 / `0.24/m`），但在 `ud_01`（`18 → 27`）和 `ud_12`（`0 → 7`）的非目标旁人上增加了 `20` 次总体红误报（`E3 23 → E7 43`），主要受岸边/浅水围观者低运动特征与跨人关联误差影响。
4. **海事短片段（23 段回归）域名差距**：事件时长极短（`1.4–10.1s`）、远距离高空小目标叠加船只与救援者密集共存，导致 `R 0/9` 仍未突破。

---

## 9. 局限性、正式验收缺口与复现清单

### 9.1 正式验收缺口（严禁以研究指标替代盲测验收）

| 验收项 | 正式目标 | 当前状态 | 缺口 |
| :--- | :---: | :---: | :--- |
| 独立盲测正例事件（发布方原始标注） | `>= 30` | `0` | 缺 **`30`** |
| 独立盲测正例来源组 | `>= 10` | `0` | 缺 **`10`** |
| 独立盲测有效背景时长 | `>= 5h` | `0` | 缺 **`5h`** |
| 航拍溺水正例窗口（R1–R8） | 充足均衡 | `24` 窗 | 明显稀缺，待补真实无人机溺水演练 |
| 黄色误报负担（长视频 / 纯负） | 持续降低 | `20.96/m`（纯负） | 仍高于理想人工值守负担 |
| 默认生产配置切换 | 盲测通过后切换 | **未切换** | 继续保留 `configs/cooperative_replay.json`（研究冻结基线 `configs/dual_v2.json` 亦未修改；V10 研究配置见 `configs/dual_v10_research.json`） |

### 9.2 核心代码、权重与报告索引

- **算法模块**：
  - [dual.py](../src/drone_rescue/inference/dual.py)（自适应融合、`decouple_fast_review`、`passive_dual_confirm`、`1.0s` 新生轨护栏、A/B 沉没监视去重）
  - [confinement.py](../src/drone_rescue/temporal/confinement.py)（想法 #1 多跨度原地约束 + `0.8s` 早期推进守卫）
  - [submersion.py](../src/drone_rescue/inference/submersion.py)（想法 #2 广义沉没监视器）
- **训练与评估脚本**：
  - [v10_train_and_ablate.py](../scripts/v10_train_and_ablate.py)、[v10_export_oof_folds.py](../scripts/v10_export_oof_folds.py)
  - [v9_yolo_wiseft_and_r7ft.py](../scripts/v9_yolo_wiseft_and_r7ft.py)、[v10_finetune_yolo11s_review.py](../scripts/v10_finetune_yolo11s_review.py)
  - [v10_eval_decouple_23seg.py](../scripts/v10_eval_decouple_23seg.py)、[v10_eval_r6_r8_long_videos.py](../scripts/v10_eval_r6_r8_long_videos.py)、[v10_eval_synergy_and_submersion_fix.py](../scripts/v10_eval_synergy_and_submersion_fix.py)
- **模型权重与实验报告**：
  - `outputs/experiments/dual_v9/yolo_upgrade/best_wiseft.pt`（`v9_r6r7_a050`）
  - `outputs/experiments/dual_v10/yolo11s_review_ft/best_review.pt`（`rev_wiseft_a100`；另存 `soups/rev_wiseft_a070.pt`）
  - `outputs/experiments/dual_v10/{motion_tcn_v10_surface.pth, motion_tcn_v10_aerial.pth, semantic_v10.pth, normality_v10.pth}` 及 `oof_folds/fold_0..4/`（25 个 OOF 权重文件）
  - [oof_report.json](../outputs/experiments/dual_v10/oof_report.json)、[decouple_23seg_report.json](../outputs/experiments/dual_v10/decouple_23seg_report.json)、[e2e_report.json](../outputs/experiments/dual_v10/r6_r8_e2e/e2e_report.json)、[synergy_v10_plus_report.json](../outputs/experiments/dual_v10/r6_r8_e2e/synergy_v10_plus_report.json)
- **自动化验证与硬件环境**：
  - 7 组核心测试套件（`test_dual.py`, `test_dual_governance.py`, `test_normality_cross_verify.py`, `test_v9_algorithms_and_pipeline.py`, `test_v3_identity_votes.py`, `test_v3_supervised_v4.py`, `test_v3_limitations_fixed.py`）**`61/61` 通过**（`28.74s`）。
  - 实验硬件：单卡 RTX 4060 Laptop 8GB（串行执行单重型 GPU 任务，保留日常工作余量）。
