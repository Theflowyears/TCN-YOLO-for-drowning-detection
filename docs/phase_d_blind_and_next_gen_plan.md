# Phase D — 独立盲测与下一代算法演进计划

> 生成日期：2026-12-27 | 定位：**将当前研究原型推进至可正式工程验收的路线图**（所有量化门槛与数据缺口均为硬约束，严禁用开发集/历史回归集替代盲测）。

## 1. 当前已完成的数据卫生与校准加固（Phase D1）

本轮已由脚本非破坏性产出至 `outputs/experiments/dual_v10/phase_d/`：
- **`train_tcn_ssl_master_clean.jsonl`**：按 SHA-256 剔除了与 `supervised_v4`（113 段视频）重叠的 **18,082 条 / 41 个视频 SHA**，保留 **43,038 条**纯无重叠自监督记录（`sup ∩ ssl_clean = 0`）。
- **`train_r6r7_dedup.txt` / `train_r6r7r8_dedup.txt`**：分别移除 **13** 与 **40** 张 byte-identical 重复训练图（`crops` vs `full_masked`），保留 `7,391` 与 `6,822` 张唯一训练图（与 `val_multi.txt` 重叠均为 `0`）。
- **`nested_calib_and_ci_report.json`**：在严格冻结的 `fold_0..4` OOF logits 上对照 Global Platt（`a_lo=0.75`）、Nested 按折 Platt（`a_lo=0.75`）与 Nested 放宽下限 Platt（`a_lo=0.20`），并补齐 `Joint_Adaptive - Semantic_cal` 的 2,000 次配对分组 Bootstrap 95% CI。

## 2. 不可自动化的正式验收硬缺口

| 验收维度 | 正式最低要求 | 当前状态 | 剩余缺口 | 准入规则 |
| :--- | :---: | :---: | :---: | :--- |
| 独立盲测正例事件 | `>= 30` | `0` | **`30`** | 必须自带发布方事件区间与逐人角色标注；禁止模型自产伪真值 |
| 独立盲测正例来源组 | `>= 10` | `0` | **`10`** | 与全部历史 `train/oof/val/diag` 零 SHA/别名/同场次重叠 |
| 独立盲测有效背景时长 | `>= 5 h` | `0` | **`18,000 s`** | 经核实无遇险事件（`verified_negative: true`） |
| 航拍水域正例窗口（训练） | `>= 200` 窗 | `24` 窗 | **`>= 176` 窗** | 达标后方可真正分离训练独立 `aerial.pth`（消除当前双域共享权重） |
| 航拍水域长视频端到端 | `>= 5` 段 | `0` 段 | **`>= 5` 段** | 补齐无人机视角 `aerial_sea` 端到端评估 |

## 3. 下一代算法演进优先级（按收益/风险排序）

1. **真正分离双域 TCN 骨干与重跑无污染 SSL**：在航拍正例达标且使用 `train_tcn_ssl_master_clean.jsonl` 的前提下，重新验证 SSL 预训练对小样本水域的收益，并真正独立训练 `surface.pth` 与 `aerial.pth`。
2. **抑制拥挤正例场景的旁观/救援错人红报**：当前 `E3 → E7` 在拥挤正例中新增 `+10 wrong_target` 与 `+10 outside` 红误报（总 `+20`）；引入“岸上/船边站立姿态先验 + 与已知活跃溺水目标的空间排斥 + 跨系统外观 Re-ID”并在独立开发集验证。
3. **接入真实机载相机全局运动补偿**：将 `camera_shifts` 从“已支持接口”接入帧间背景光流/特征点平移估计（已修复 `confinement.py` 多目标补偿 Bug），在移动无人机长视频上做开/关消融。
4. **解决海事短片 `R 0/9` 与小目标半沉头部漏检**：针对 `<5 s` 极短落水片段补充“瞬时入水冲击 + 高频水花”快路径测试；结合更高分辨率切片与时序关联恢复（occlusion-resilient Re-ID）降低双人纠缠碎片化。
5. **实时化部署优化（目标 `>= 10 Hz`）**：当前 RTX 4060 Laptop 上为 `2.09 Hz`；优先将 `yolo11n-pose.onnx` 切换至 CUDA/TensorRT provider，对 `reviewer`/`vessel`/`ROI` 做批处理或跳帧复用，并使用 TensorRT FP16/INT8 量化评估精度回退。

## 4. 单次开封盲测执行纪律

1. 使用 `scripts/run_dual.py blind --config <frozen_cfg> --manifest <label_free_manifest> --seal <signed_seal>` 执行冻结推理（已加 `_HEX64` 路径穿越校验）。
2. 仅在全部预测落盘并固化摘要后，执行一次 `scripts/run_dual.py evaluate`；若未通过，保留原始结果并将该批盲测降级为下一轮回归集，严禁同批反复调参重宣盲测成功。
