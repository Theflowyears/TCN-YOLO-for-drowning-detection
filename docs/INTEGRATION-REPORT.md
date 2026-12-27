# 整合与一致性报告（2026-10-27）

## 0. 结论

- **重写仓库**：`drone-rescue-rewrite`（整合起点 `fd9d6c1`；后续 `d5636f2` 配置派生修复、`e47de41` video registry；最新提交见 `git log`），**143 passed / 0 skipped / 0 failed**。
- **参考仓库**：`drone-rescue-detection`（最新提交见 `git log`），**239 passed / 0 failed**。
- 两仓库的 tracking、windows、告警积分器、TCN 前向、bootstrap 已做数值/字节级对审；融合与损失只在 float32 舍入误差内存在差异。
- 重写侧现在是**完整的数据/时序/训练/评估算法库 + 无头烟雾 + 静态 UI 演示**；仍**不是**可直接播放视频的检测器应用（见 §4）。

## 1. 跨仓库数值探针（本轮实测）

| 探针 | 方法 | 结果 |
|---|---|---|
| Tracking | 同一检测序列（类别翻转 / 短空洞 / 长空洞 / 双目标）跑两边 `TrackManager`，dump active/finished 轨迹 | JSON `diff` 为空 |
| Windows | 同一条 8 帧 Tracklet（类别 0/1/2 混合，window=16, stride=3）跑两边 `make_windows`，dump `to_manifest()` | JSON `diff` 为空 |
| 告警积分器 | 同一 13 帧分数序列（含死区 / 硬清零 / 连续命中），dump `(credit, fired)` | 序列逐位一致 |
| TCN 前向 | 原仓库随机初始化 → 保存 state_dict → 重写模型 `load_state_dict` → 同一 `x/mask` 前向 | 键集合 `missing=[] / unexpected=[]`；window/frame logits 最大差 **0.0** |
| 融合 | conf ∈ {0.95,0.7,0.3} × p_tcn ∈ {None,0.9,0.2}；原仓库输出概率 vs 重写 sigmoid(log-odds) | 最大差 **~1e-8**（原仓库校准走 float32） |
| 损失 | z ∈ {-2,0,2.2} × y ∈ {0,1} × smoothing ∈ {0,0.05} | 最大差 **~1e-6**（原仓库 float32 / 重写 float64） |
| Bootstrap | 两仓库 `evaluation/bootstrap.py` | `diff` 为空（字节一致） |

## 2. 本轮修复的不一致

| 项 | 修复 |
|---|---|
| `reset_below` | 重写占位 0.35 → **0.4**（原仓库生产值），并加跨仓库默认值回归锁 |
| 告警默认值 | 重写 `min_credit 2→5`、`decay 0.05→0.5`、`cooldown 5→8s`、`threshold 0.5→0.65`，与 `PipelineConfig` / `pipeline.yaml` / web-ui 同步 |
| 融合公式 | 文档/UI 中漏写 `(1-w)` 的地方统一为 `w·logit(p_tcn)+(1-w)·logit(conf)`；缺证据兜底仍是 `logit(conf)`（不乘 `1-w`） |
| §6.2.1 前端镜像 | fusion/tcn_only 缺时序证据改为**不打分、不进积分器**；仅 `yolo_only` 演示 legacy 检测支兜底 |
| 标签平滑 | 重写 `masked_multi_task_loss` / `TrainConfig` 增加 `label_smoothing=0.05`，与原仓库训练协议一致 |
| Task 4 评审 | 确认 run-ledger 已有「补跑」记录（Spec ✅ / Approved），报告中的「未见留痕」关闭 |
| 原仓库缺 Task 15 | 补齐 `evaluation/bootstrap.py`，与重写版本字节一致 |
| 打包入口 | 删除 `pyproject.toml` 中指向不存在的 `drone_rescue.cli:main` 的入口点；CLI 统一走 `scripts/` |

## 3. 有意保留的差异（不是缺陷）

| 差异 | 原因 |
|---|---|
| 原仓库是 YOLO 视频运行时；重写是算法库 + 无头烟雾 | 重写侧尚无 `TemporalRiskModel`/YOLO 入口；端到端视频仍用原仓库应用 |
| 原仓库 `fuse_risk(probabilities) -> float/FusedRisk`；重写 `fuse_scores(logits) -> FusedScore` | 重写把温度校准留在调用方；两者组合后的概率输出已对审一致 |
| 原仓库状态机 `update(track_id, risk, timestamp)`；重写 `update(track_id, score, frame_index)` + `cooldown*fps` | API 形态不同，积分/发射语义已逐位对审 |
| 原仓库 `_augment_features` 会把约 4% 时间步置零但 mask 仍标有效 | 已知训练/服务不一致；重写训练侧**不做该增强**，不复制缺陷 |
| 原仓库 `protocol.aggregation="fold_logit_average"` | 实际是参数空间平均，命名不准；重写用准确的 `fold_param_average` |
| 原仓库逐折温度；重写池化温度 + 顶界标记 | 重写保留 `temperature_at_search_bound` 注记，避免把未收敛温度当校准 |

## 4. 未执行 / 外部资源项（不得写成已完成）

| 项 | 状态 |
|---|---|
| Task 20 YOLO A1–A4 GPU 训练 | 已实际训练 30 epochs（RTX 4060）；**拒收**：DST test mAP50 0.288，弱于旧模型 AP50 0.321 |
| Task 23 TCN 真实重训 | 已实际训练 3 组；**拒收**：留出 test AUC 0.541，真实视频概率 ~0.51，`use_tcn=false` |
| Task 21 video registry / 多目标重建 | **registry 已实现**（显式标签、父目录键、未登记视频覆盖检查）；真实视频的多目标重建未执行 |
| Task 24 真实视频端到端 | 已跑 drowning/normal 真实视频（新/旧检测器 + TCN auto/on）；均为 0 告警，原因已诊断（检测召回低 + TCN 无判别力） |
| Task 25 真实性能报告 | 已有真实分域指标（val/test/每源）与负结果报告；无独立测试，`verdict=not_proven` |
| 前端 F3 浏览器回归 | 本轮只改默认值与镜像语义，**未重新截图** |
| 独立测试集 | 不存在；所有阈值/温度/OOF 均偏乐观 |

**部署状态**：`person_agnostic` 在 TCN 不可用时端到端告警数为 **0**（设计行为）。2026-10-27
真实重训后 TCN 仍不可用（test AUC 0.541），因此保持禁用；模型质量主张一律 `not_proven`。
完整重训指标与数据许可见 `../drone-rescue-detection/docs/RETRAIN-2026-10-27.md`。

## 5. 复现

```bash
# 重写仓库
cd drone-rescue-rewrite
python -m pytest -q          # 143 passed

# 参考仓库
cd ../drone-rescue-detection
./.venv/Scripts/python.exe -m pytest -q   # 239 passed

# 完整脚本链路（合成小数据）
python scripts/build_tcn_data.py --root <demo> --appearance none
python scripts/train_tcn.py --root <demo> --folds 2 --epochs 1
python scripts/run_ablations.py --root <demo> --folds 2 --epochs 1
python scripts/compare_models.py --records <records.json>
python scripts/smoke_test_e2e.py --frames 24
python scripts/measure_tracking_mechanics.py --root <demo>
python scripts/build_person_labels.py --root <demo>
```

## 6. 文件锚点

- 缺证据修复：`drone-rescue-detection/src/drone_rescue/inference/pipeline.py`（`FusedRisk` / `can_alert`）。
- 重写契约：`drone-rescue-rewrite/src/drone_rescue/pipeline.py`、`alerts.py`、`training/train.py`。
- 共享 bootstrap：两仓库 `src/drone_rescue/evaluation/bootstrap.py`（字节一致）。
- 过程台账：`../coop/PROGRESS.md` 步骤 31–32。
