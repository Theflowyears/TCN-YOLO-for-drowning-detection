# 全链路算法重写报告（Task 25 模板 · 2026-10-27）

> **状态声明**：本报告记录的是**代码与协议层面**的完成情况。真实 GPU 训练
> （YOLO A1–A4 / TCN Task 23）与真实视频端到端评估**尚未执行**，因此本文
> **不提供任何性能提升数字**。模型质量主张一律 `not_proven`。

## 1. 摘要

- 重写仓库 `drone-rescue-rewrite`：143 passed / 0 skipped。
- 原仓库 `drone-rescue-detection`：239 passed（参考实现/可运行检测器）。
- 已闭合的缺陷：类别锁导致轨迹断裂（1）、`linspace` 伪填充（2）、BatchNorm
  因果性/统计量（3、6）、概率空间线性融合（4）、告警死区驻留（5）、单帧清零
  与 16 帧发射地板（7）、离线/在线两套跟踪身份（8）。
- 新增的规范修订：**§6.2.1 缺时序证据不打分/不发射**（T2 bystander 误报）。

## 2. 背景与缺陷

原实现的关键失败模式：

1. 关联锁类别 → 游泳到溺水转变断轨；
2. 窗口用 `linspace` 复制填充 → 伪造时间平滑；
3. BatchNorm1d 跨时间统计 → 训练/推理分裂；
4. `0.4·conf + 0.6·p_tcn` 概率线性融合 → 两支不可比；
5. 告警积分器无 cap、无硬清零 → 陈旧信用一帧触发；
6. 单头 TCN + 无掩码 → 因果零填充参与归一化/池化；
7. 只有满 16 帧才出概率 + 单帧候选清零 → 最短告警时长 ~20 帧；
8. 离线适配器与在线管线各一套跟踪 → `max_age` 名同实异。

## 3. 方法与契约

| 层 | 做法 |
|---|---|
| 关联 | 无类别锁几何打分（IoU / 外推中心 / 面积）+ 最优指派；外推按盒尺寸限幅 |
| 跟踪 | 真实帧号差计龄（assign 前）、`max_age`、EMA 速度、公开访问器 |
| 窗口 | 真实长度 + mask；标签 = 窗口内任意帧溺水；短窗口不填充 |
| 运动学 | 整条轨迹算一次再切片；8 维、真实 `frame_gap`、无 `hit_ratio` |
| 特征 | 紧凑存储 + `lengths` + mask；零向量拒收；fp32 |
| 模型 | 掩码因果 TConv + CausalGroupNorm + 双头（window/frame） |
| 损失 | EFL 标准形（gamma 正整数）+ 掩码多任务 + label smoothing 0.05 |
| 训练 | 分组分层 K 折；部署权重 = **折参数平均**（无全集重训）；OOF 温度/阈值 |
| 校准 | 双支温度；YOLO 支独立 json；误报预算阈值；缺证据不走校准分数 |
| 融合 | `w·logit(p_tcn_cal) + (1-w)·logit(conf_cal)`；缺证据取 `logit(conf)` |
| 告警 | 漏积分：命中 +1（cap=min_credit）、死区衰减、`reset_below` 硬清零、发射归零 |
| §6.2.1 | 无时序证据：`score=None`，不进积分器；`detections` 带 `evidence_state` |
| 评估 | 配对分组 bootstrap（按源组重采样）；CI 跨 0 → `not_proven` |

## 4. 数据与基线（继承自参考仓库实测）

- 当前 manifest：**131 轨迹 / 168 窗口 / 130 溺水标签窗口 / 1667 样本**。
- 旧 greedy 基线：98 / 128（精确复现）。
- 历史链条：137/174/96（桥接，已废）→ 131/168/89（删桥接）→ 131/168/130（any-frame 标签）。
- 窗口长度分布 4–16，112/168（66.7%）带掩码；窗口级正例先验 77%，帧级 62.6%。
- **禁止**把「62 条含类别变化的轨迹」写成 62 次溺水事件：这是上界，真实转变精度由
  `id_switch_rate` 用数据裁决。

## 5. 实验状态

| 项 | 状态 |
|---|---|
| 单元/集成测试 | 143 passed（重写）/ 239 passed（参考） |
| 无头烟雾 | `first_alert_frame=1`（min_credit=2, min_length=1；机制验证，非视频性能） |
| 跨仓库一致性 | tracking/windows/alerts/TCN 逐位一致；融合/损失 float32 误差内；bootstrap 字节一致 |
| YOLO A1–A4 | **未执行**（GPU/数据） |
| TCN 真实重训 | **未执行**（Task 23） |
| 真实视频端到端 | **未执行** |
| 消融 verdict | 未在真实数据上产生；任何「改进」主张均为 `not_proven` |

## 6. 局限（必须随任何汇报披露）

- OOF 阈值/温度与部署权重（折参数平均）不严格同一，相对独立集偏乐观；项目没有
  独立第三份时序数据可消除。
- 负样本稀缺（窗口级非溺水 38，其中满长度仅 8）；全正例 F1 基线在 val 上为 0.765，
  接近旧文档的「模型质量」0.764 —— 零技能模型在 val 上不可区分。
- `person_agnostic` 的候选集包含所有轨迹，`conf` 只表示「有人且框可靠」；缺时序
  证据时不得用检测支单独告警（§6.2.1）。
- 重写侧没有 YOLO/TCN 实时运行时；`smoke_test_e2e.py` 是无头机制烟雾。
- 原仓库仍保留 `_augment_features` 的「置零但 mask 有效」缺陷；重写训练侧未复制。

## 7. 复现

见 `README.md` 的快速开始与 `docs/INTEGRATION-REPORT.md` §5。核心命令：

```bash
python -m pytest -q
python scripts/build_tcn_data.py --root . --appearance mobilenet
python scripts/train_tcn.py --root . --folds 5 --epochs 60 --device 0
python scripts/run_ablations.py --root . --folds 5 --epochs 60 --device 0
python scripts/compare_models.py --records records.json
```

## 8. 结论

代码层面的全链路契约已闭合，跨仓库行为已对审；但**没有真实重训与独立测试，
不能声称任何性能提升**。`person_agnostic` 在 Task 23 落地前端到端告警数为 0
是设计行为；`verdict` 一律以 bootstrap 的 CI 为准，跨 0 只能记为
「结构修正，未证实提升」。
