# web-ui —— 管线视觉调试台（v0）

前端视觉调试的基座（F1，zcode 产出；F2.1 优化，qoder）。**合成演示数据 + 契约镜像实现**，不含真实推理。

## F2.1 变更摘要（qoder，对应 VISUAL-ISSUES I2/I4/I5/I6 + 三态）

- **I2 裁定落地**：`pipeline-mirror.js` 的 credit 状态机改为裁定契约（命中封顶
  `min(credit+1, min_credit)`、`risk<reset_below` 硬清零、死区衰减、发射归零），
  积分条量程恒为 `0…min_credit`；量程顶部的「已达上限·待冷却」画紫色独立状态。
  面板可选 `legacy` 契约**仅作旧行为对照**；原仓库 Task 12 起 shipped 后端口径已为封顶契约。
- **三态区分（T4/I5）**：无时序证据=灰虚线弱框/弱标签、证据低=类别色、达阈值=红粗框；
  §6.2.1 起 fusion/tcn_only 的缺证据帧**不打分、不进积分器**；仅 `yolo_only`
  演示 legacy 检测支兜底（琥珀虚线环、标「非时序确认」）。
- **I4**：参数面板分组紧凑（门控与融合 / 积分状态机 / 会话真值），≤950px 高视口下
  画布限高 + 参数面板内部滚动，轨迹/告警面板进入 720p 首屏。**T5 局限横幅不折叠、不移动。**
- **I6**：检测框标签贴右缘/上缘时翻转锚定并钳制在画布内。
- **TCN 诚实指示**：顶栏 chip 三态显示 `tcn_enabled`（参与门控 / 已载入·未评分 / 未启用·未评分），
  参数面板可演示翻转 `session.tcn_enabled`（关=时序概率恒缺失）。
- **回归复现钩子**：URL 查询参数直达状态，无需手点——
  `?f=200`（溺水确认段）、`?f=3&mode=yolo_only`（暖机兜底发射）、
  `?f=150&contract=legacy`（未封顶对照）、`?f=200&tcn0`（TCN 关闭态）。
  截图见 `coop/../../drone-rescue-detection/.superpowers/sdd/.../f21-shots/`（gitignored 暂存）。

## 打开方式

- 直接双击 `index.html`（file:// 协议即可），或
- `python -m http.server 8734 -d web-ui` 后访问 http://localhost:8734（端口 8734 为
  zcode F1 轮起的约定端口，F2.1 沿用）

## 数据与实现的诚实声明

- `js/demo-data.js`：合成会话，**字段名对齐真实管线输出**（coop TODO qoder 节 T6）：
  `frames / detections / fps / average_latency_ms / tcn_enabled`，检测项
  `bbox / track_id / cls / yolo_confidence`，时序 `tcn_probability`
  （null = 暖机区无时序证据，T4）。接真实数据时用 `outputs/reports/run_*.json`
  的同名字段替换 `buildDemoSession()` 的返回即可。
- `js/pipeline-mirror.js`：`alerts.py`（min_credit 积分 + 按帧衰减 + min_length
  发射起点 + cooldown）与 `pipeline.py`（`w·tcn+(1-w)·检测` 融合 + detection_mode +
  §6.2.1 缺证据不打分）的**演示镜像**；权威实现是 `src/drone_rescue/**`，不得当生产代码使用。
- 告警默认值已与参考仓库对齐：`threshold 0.65 / min_credit 5 / decay 0.5 /
  cooldown 8s / reset_below 0.4 / w 0.6`。
- 遵守 qoder 的 T1–T6 陷阱（见 `coop/TODO.md` qoder 节）：生效阈值与 checkpoint
  死元数据分离、类别数据驱动渲染、告警判定来源标注、时序证据三态、指标带 n 与
  固定局限横幅、真实字段名绑定。

## 已知边界（v0 有意不做，归 F2）

见 `coop/VISUAL-ISSUES.md` 与 qoder 的 F2.1–F2.5 划分。扩展点：替换
`buildDemoSession()` 数据源即可接真实会话；温度字段等 Task 10 产物落地后接入。

## 归属

F1 由 zcode 产出；F2 起 qoder 只写本目录（用户 2026-10-27 解禁
`drone-rescue-rewrite/web-ui/**`）。
