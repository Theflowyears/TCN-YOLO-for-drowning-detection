# 模块 ↔ 任务对照（最终状态）

> 2026-10-27 整合完成。重写仓库 **143 passed / 0 skipped**；参考仓库
> `../drone-rescue-detection` **239 passed**（最新提交见 `git log`）。详细一致性证据见
> `docs/INTEGRATION-REPORT.md`，方法与局限见 `docs/algorithm_rewrite_report.md`。

权威来源（**只读**，位于原仓库 `../drone-rescue-detection/`）：

- 设计：`docs/superpowers/specs/2026-10-26-full-chain-algorithm-rewrite-design.md`
- 计划：`docs/superpowers/plans/2026-10-26-full-chain-algorithm-rewrite.md`
- 续做清单：`docs/superpowers/plans/2026-10-26-resume-notes.md`
- 过程台账：`docs/superpowers/plans/2026-10-26-run-ledger.md`

## 已完成（重写仓库）

| 模块 | 计划 Task | 状态 | 关键契约 |
|---|---|---|---|
| tracking/geometry.py | 1/3 | done | 叶子模块、IoU/质心/Detection |
| tracking/association.py | 1 | done | 无类别锁 + 最优指派 + 外推限幅 |
| tracking/tracker.py | 2/3 | done | 帧差计龄（assign 前）、max_age、EMA、公开访问器 |
| tracking/tracklets.py | 3 | done | 标注帧 → tracklet，逐帧类别保留 |
| tracking/mechanics.py | 22 | done | 类别转变率/空洞，只验机制 |
| temporal/windows.py | 4 | done | 真实长度+mask、any-frame 标签 |
| temporal/kinematics.py | 5 | done | 8 维、真实 frame_gap |
| temporal/features.py | 6 | done | 变长安全、零向量拒收、fp32 |
| temporal/tcn.py | 7/8 | done | 掩码因果 TConv + GroupNorm + 双头 + loader |
| temporal/losses.py | 9 | done | EFL 标准形 + 掩码多任务 + smoothing 0.05 |
| temporal/appearance.py | 6 | done | MobileNetV2 可选外观 |
| calibration.py | 10 | done | 双支温度 + 误报预算 + calibrate_probabilities |
| training/train.py | 11 | done | 分组折、折参数平均、OOF、train_tcn checkpoint |
| training/yolo.py | 20 | 代码就绪 | GPU 训练入口；未跑真实训练 |
| alerts.py | 12/13 | done | cap + 硬清零 + 衰减 + 发射归零 |
| pipeline.py | 14 | done | 候选集 / 融合 / §6.2.1 evidence_state |
| evaluation/bootstrap.py | 15 | done | 配对分组；CI 跨 0 → not_proven |
| evaluation/metrics.py | 16/25 | done | 混淆矩阵 / balanced acc / AUC |
| evaluation/compare.py | 16 | done | 旧 checkpoint 缺 dilations 报清晰错 |
| evaluation/ablations.py | 23 | done | 三臂 + 配对 bootstrap |
| data/manifest.py | 6 | done | manifest / YOLO 标签解析 |
| data/build.py | 6 | done | 标注帧 → payload 全链路 |
| data/person_mirror.py | 17 | done | Person 单类硬链接镜像 |
| data/video_registry.py | 21 | done | 显式标签/父目录键/覆盖检查；多目标重建外部 |
| inference/smoke.py | 24 | 机制烟雾 | 首个告警帧；非真实视频 |
| scripts/* | 6/11/16/17/20/22/23/24 | done | 7 个 CLI + train_yolo/train_tcn |
| web-ui/ | F1/F2.1 | done | 零依赖演示；本轮同步 §6.2.1 镜像 |

## 未执行（外部资源）

| 项 | 原因 |
|---|---|
| YOLO A1–A4 真实 GPU 训练（Task 20） | 需要 GPU/真实数据/权重 |
| TCN 真实重训与消融（Task 23） | 同上 |
| 真实视频端到端（Task 24） | 需要 YOLO/TCN 运行时与权重 |
| 多目标重建（Task 21 后半） | 需要真实视频与标注决策；registry 已实现 |
| 独立测试集指标（Task 25） | 不存在独立于折的数据 |

## 环境纪律

- 一律 `python -m pytest`，**不要**用 `.venv\Scripts\*.exe` 包装器。
- 提交用 `git -c user.name=... -c user.email=...`，不改 git config；不 push、不合并、不切分支。
- 不硬编码绝对路径；用 `Path(__file__).resolve().parents[N]`。
