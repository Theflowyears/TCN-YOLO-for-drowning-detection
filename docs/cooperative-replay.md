# YOLO 与 TCN 协同回放记录

2026 年 12 月 12 日。当前用途为离线演示和失败分析。新组合在已多次查看的 13 段回归中正确判断 9 段，命中 1/4 个模拟事件，漏掉 3 个。数据不足以证明能在真实救援中可靠工作。

## 证据怎样进入告警

1. 水面 YOLO 在整帧和四个重叠区域找人。置信度达到 0.18 才能新建轨迹，0.06 至 0.18 的框只参与已有轨迹的二次匹配。参考 [ByteTrack](https://arxiv.org/abs/2110.06864) 的弱检测关联思路。协同模式还限制了相邻框的面积比，超过三倍禁止接续。轨迹在原视频中最长间隔为 14 帧与 0.4 秒中的较短者。
2. 每秒抽取 10 次观测。两路因果 TCN 看同一条轨迹的局部光流、周围水面运动和框运动。新分支去掉了画面纵坐标，使用前景与周边的亮度差。用归一化框面积的平方根作为目标尺度，低于 3% 使用航拍分支，高于 8% 使用水面分支，中间线性过渡。两路学习的是来源不同的动作样本，尺度只近似反映拍摄视角。
3. 用最近 0.8 秒内的强框次数、相邻框重叠以及 TCN 当前帧与窗口分数是否一致判断可信程度。弱框可以维持轨迹，单靠它不能持续累积告警。独立 YOLO11s 与当前轨迹一对一匹配，至少两次人员复核才允许候选通过。这个条件对微小目标较苛刻。
4. 姿态分支参考[人体关键点用于溺水识别的研究](https://ieeexplore.ieee.org/abstract/document/10893825)。YOLO11n-pose 在同一轨迹至少三次看到手腕高于同侧肩部时，按近期支持比例增强已有的动作分数。没有动作分数时不会因举手触发告警。分数上限为 1，未经概率校准。关键点缺失时保留原分数。
5. 在开发视频中选出 0.92 的告警阈值和 7 分的积分要求。告警后同一轨迹冷却 8 秒。编号变化仍可能让同一人短时间内重复报警。对任何有时间标注的求救事件，只有报警框与插值目标框的 IoU 至少为 0.30 才算命中。错人、缺框、事件时段外的报警分别计数。多次命中一个事件只算一次召回。

## 训练与对照

沿用同一水面 YOLO 和自监督预训练编码器。原 551 个运动窗口仅有 4 个来源组兼有正负标签。新训练脚本按类别及来源均衡抽样，在同一来源内让正例得分高于负例，另对亮度、尺度、位置变化作一致性约束。配对按拍摄来源进行，不能保证每对样本都处于同一镜头。用当前检测器和跟踪器重放标注训练视频，连续匹配至少 5 次才保留窗口，增加 106 个水面和 186 个航拍窗口。新录制来源另加 188 个负例窗口。最终航拍分支 479 个窗口，水面分支 552 个，合计 1,031 个。窗口有时间重叠，独立正例拍摄场次仍稀缺。

新增的四段视频为[冲绳泳池救生员](https://www.dvidshub.net/video/909354/lifeguard-spotlight)、[海滩救生员入水](https://www.dvidshub.net/video/760646/stay-safe-camp-pendleton-beaches)、[洛杉矶海上吊运](https://www.dvidshub.net/video/147367/coast-guard-and-los-angeles-baywatch-conduct-training)和[海滩冲浪](https://www.dvidshub.net/video/525732/cpen-lifeguard-advice-beachgoers)。下载共约 317 秒，核对过帧数和内容。只使用其中 5 个短区间，合计 16.8 秒。加入训练后，这些视频不再承担独立验证。筛选依据和哈希见 `outputs/joint/coop_training_negatives.json`。

| 对照 | 开发命中 / 5 | 回归命中 / 4 | 回归误报 | 说明 |
|---|---:|---:|---:|---|
| 原始运动分支末帧 | 2 | 0 | 5 | 开发误报超限 |
| 原始运动分支加可靠性门控 | 1 | 0 | 1 | 漏掉全部回归事件 |
| 双分支，阈值固定 0.53，积分 3 | 4 | 1 | 19 | 5 次报错目标 |
| 上行加入 188 个负例窗口 | 4 | 2 | 34 | 固定阈值下误报反增 |
| 新双分支与持续举手证据 | 2 | 1 | 2 | 阈值 0.92，积分 7 |
| 再增加人员复核 | 1 | 1 | 1 | 阈值 0.92，积分 7 |

负例扩容带来了分数分布变化，不能把联合改善单独归因于数据扩充。额外尝试的接近动作惩罚在固定 0.53 时让误报从 19 降到 18，也让开发事件从 4 降为 3，冻结配置未启用。姿态模型在两段近景演练目标的 18 个抽样时刻中有 15 次能同时看到肩部和手腕，在远距离漂浮的 7 个时刻均未找到匹配。后续需要独立的小目标复核方式和无举手动作的演练正例。

## 复跑与核对

在项目根目录、现有训练环境中执行。冻结入口使用 `configs/cooperative_replay.json`，校验五份模型文件的 SHA-256。通用人员权重沿用相邻工程的 `../drone-rescue-detection/weights/pretrained/yolo11s.pt`。姿态模型来自 [Ultralytics 官方发布](https://github.com/ultralytics/assets/releases/tag/v8.3.0)。单视频回放保留逐帧框和风险轨迹。

```powershell
$python = '../drone-rescue-detection/.venv/Scripts/python.exe'
& $python scripts/run_frozen_cooperation.py --manifest outputs/joint/maritime-waterborne-rescue-diagnostic.json --out outputs/joint/replay_check.json
& $python scripts/audit_joint_alerts.py outputs/joint/replay_check.json --threshold .92 --out outputs/joint/check_alerts.json --show-group dvids:954300
```

本轮运行记录在 `outputs/joint/coop_verified.json`。开发集 10 段，命中 1/5，零误报。回归集 13 段来自 8 个组，普通准确率 69.2%，平衡准确率 56.9%，事件召回 25%，86.9 秒背景中误报 1 次，折算 0.69 次/分钟。唯一命中的[夏威夷演练](https://www.dvidshub.net/video/954300/train-trainer-rescue-watercraft-course-mcbh)在 45.40 秒和 47.70 秒分别由轨迹 3 和 13 报警。首报延迟 0.95 秒仅代表这个事件。样例见 `outputs/joint/coop_confirmed_audit.jpg`。本轮模型和算法经过反复比较，回归达标没有独立测试的效力。冻结入口会标记重复的文件摘要及来源组，还需人工核查不同剪辑是否来自同一拍摄场次。没有开展实飞、水域现场试验或安全验收。

## 冻结以后新增的场景检查

在[海上救助录像](https://www.dvidshub.net/video/460426/coast-guard-aircrew-responds-boater-distress)的 1,506 帧中出现一次报警。第 207 帧的报警框落在舱口伸出的手臂上，见 `outputs/joint/coop_boat_review.jpg`。要求姿态模型同时高置信识别鼻与眼，会使开发集唯一命中的事件消失，因此没有启用这个选项。另对[圣巴巴拉吊运演练](https://www.dvidshub.net/video/964171/uscg-air-crew-demonstrates-life-saving-techniques-santa-barbara-exercise)完整 1,979 帧和[水面救援训练](https://www.dvidshub.net/video/693051/coast-guard-conducts-surface-swimmer-rescue-training)第 1,894 至 2,008 帧进行固定参数推理，均无报警。后一个区间可辨认的是携救生圈接近的救援者，演练对象在镜头后方。三项均不计入前文准确率。

冻结入口会用 possible_duplicate_of 标记不同编号但有连续重叠观测的告警，原始记录和指标保留。复核结果在 `outputs/joint/coop_duplicates.json` 中，轨迹 13 的告警标记为可能重复轨迹 3 的告警。完整测试套件随后增加了该行为的测试，共 239 项通过。

## 训练复现顺序

1. 在原有预训练资料基础上，用 `scripts/build_online_motion.py` 依次生成 online_motion.pt、both_motion.pt（传入 --aerial）、role_motion.pt（传入 --hard-negatives outputs/joint/coop_training_negatives.json）。上一步输出作为下一步的 --base。起点是 paired_rescue_motion_waterborne.pt。训练复放使用 tcn_waterborne_motion.pth 记录输入窗口，检测器与冻结配置相同。
2. 运行 `scripts/train_paired_motion.py`，两个分支都传 --relative、--initial 指向 tcn_encoder_v4.pth，默认随机种子 42、训练 10 轮。航拍分支用 --branch aerial 及 both_motion.pt，水面分支用 --branch surface 及 role_motion.pt。来源限制、训练损失、数据及初始权重哈希随权重另存。
3. 通过 `scripts/cache_joint_windows.py` 缓存 23 个片段的轨迹窗口，`scripts/cache_person_review.py` 与 `scripts/cache_pose_evidence.py` 保存人员和姿态证据。`scripts/compare_joint_gates.py` 进行同轨迹对照。`scripts/run_joint_video.py` 负责原视频重跑，后续无需重新选阈值时使用冻结入口。完整源数据和权重留在本机，数据目录、权重、运行产物受 .gitignore 排除。
