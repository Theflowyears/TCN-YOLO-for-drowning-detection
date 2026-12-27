# 2026-12-14 水上救援联合识别实验

本轮在 drone-rescue-rewrite 内运行。使用 outputs/experiments/joint_1214 下的 research_candidate.json 进行离线研究。保留原配置，未切换部署。候选仅用于复核，红色指算法确认条件成立，实际遇险仍需人工核实。

## 一、数据边界与去重

|指标|上一轮|本轮|倍数|
|---|---:|---:|---:|
|图像候选原帧|21794|74286|3.41|
|实际微调 YOLO11n 的训练图|3794|8000|2.11|
|TCN 有监督原帧，含漂浮代理|1009|3422|3.39|
|TCN 有监督原帧，排除漂浮代理|590|2171|3.68|
|TCN 自监督训练原帧|17668|35753|2.02|
|真实检测轨迹窗口|35|82|2.34|
|真实检测轨迹覆盖原帧|108|249|2.31|
|外部隔离区图片|1200|2472|2.06|
|外部隔离区视频|3|7|2.33|

训练规模与候选库各自计算。3422 帧按源文件哈希和原帧号去重，其中 646 帧有演练正例，1609 帧有对照，84 帧同时含两类目标。另有 1251 帧漂浮代理。82 个预测窗口仅增加 22 个不同原帧，合并共 3444 帧。人工轨迹训练来源组由 7 增至 9，密集抽帧提高时间覆盖，独立场景增长有限。

已解码核对 40 段 MOBDrone 训练日录像，增加 52492 个候选帧，抽出 17497 张训练副本。expanded/train.txt 共 25497 张，本轮实际训练用 detection/train.txt 的 8000 张。额外清单尚未训练，需控制同一录像的相邻帧占比。近重复筛查覆盖旧图 21794 张、留出图 495 张、外部图 2472 张，未包含新增密集索引。

## 二、外部数据

SeaDronesSee 2200 张，浮标 272 张，Malta 3 段，另下载并校验 4 段 DVIDS。Zenodo 部分请求持续返回 503，未完成的文件不计数。新增视频中，[博德加湾泳员训练](https://www.dvidshub.net/video/739126/coast-guard-station-bodega-bay-trains-surface-swimmers) 和 [夏威夷水上救援演练](https://www.dvidshub.net/video/925806/2024-mcbh-101-critical-days-summer-water-safety-demonstration-b-roll) 的 6 条关键框轨迹用于试验训练。其余两段保留待审。演练和代理数据不能直接推断真实遇险表现。

review/index.html 可逐图修订人员框、查看相似图、导出决策。1944 张有初始框，共 11181 框。809 张有相似项，1368 对达到筛查条件，已登记留出集命中 0 对。没有将未复核图片自动纳入训练或将空框视为负例。图像正式批准 0 张。quota.json 缺少冻结基线和签核台账，三类正式三倍目标均未验收。既有暂定门槛为 65403、14400、125478，不能用候选或重复滑窗替代。

## 三、模型训练

YOLO11n 从上一轮 balanced 最优权重继续 3 轮，640 像素，批量 8，AdamW，初始学习率 0.00025。验证精确率 54.78% → 43.16%，召回率 44.58% → 51.74%，mAP50 48.72% → 42.68%，mAP50–95 18.87% → 15.08%。扩大样本后召回上升，定位和精确率下降，暂缓直接叠加全部相邻帧。训练期间最低可用内存约 4.95 GB，未持续保持 20% 余量。

自监督使用 28 段训练日录像、三相位的约 10 Hz 时序，按源分组切分，训练 7799 窗口，验证 678 窗口、3245 原帧。掩码率 0.4，18 轮最佳验证损失 0.11017。不同划分的损失不直接比较。监督阶段使用 32 维局部运动特征、16 步窗口，水面 228 和航拍 328 窗口分别微调 10 轮。另加入 YOLO 预测轨迹训练 42、123、2026 三个种子，逐分支平均 logits 做集成对照。最终选用人工轨迹版本 field，预测轨迹版本仅参与对照。

## 四、联合推理

双检测器 YOLO11n + YOLO11s 使用全图和 2×2 分块，经 IoU 0.5 的 NMS 合并。通用 YOLO11s 复核人员，姿态网络提供举手证据。复核模型与检测器存在同源权重，不能视作独立统计证据。按目标尺度组合水面和航拍 TCN。窗口与当前步按 0.65 和 0.35 混合，扣除差异，再用近期中位数平滑。YOLO 的可靠性折扣系数为 0.85 + 0.15 × 可靠度，0.85 表示最低保留比例。动作风险由 TCN 提供。

至少 3 次有力检测且最近一次距当前不超过 0.21 秒，轨迹间隔超过 0.4 秒重置。黄色要求短时至少 4 票，一般阈值 0.82，人员复核通过时 0.65。红色要求黄色状态且当前人员复核通过，常规风险阈值 0.90、累计 20 单位或连续 20 次极高分。辅助路径要求最近 0.45 秒内同一轨迹 5 次均有人员复核、举手、动作与风险分均至少 0.65。单帧姿态不能触发红色。

## 五、评估与失败分析

开发集 10 段 5 事件，按红色每分钟误报预算、黄色和红色命中、误报、重复、延迟排序。5 个候选组合分别比较固定阈值、开发集校准、延长确认、举手辅助和组合策略。另含旧融合和不同种子对照。回归集已反复查看，算法迭代存在适配风险。以下只作诊断。

|回归集方案|黄色命中|黄色误报|红色命中|红色误报|
|---|---:|---:|---:|---:|
|旧严格配置 median|2/4|7|1/4|0|
|旧宽松配置 graded|3/4|26|1/4|1|
|此前 aligned_replay|1/4|13|1/4|3|
|双检测器与三种子集成校准|0/4|5|0/4|0|
|双检测器与 field 延长确认|2/4|4|0/4|0|
|双检测器与 field 联合确认|2/4|4|1/4|0|

最终开发集黄色 4/5、误报 11、重复 2，红色 1/5、误报 0，命中延迟 5.806 秒。回归集黄色误报含 3 次认错人和 1 次事件外告警，命中延迟中位数 0.976 秒。红色唯一命中延迟 1.451 秒，较旧严格配置晚 0.801 秒。954300 第二段只有 2 帧满足举手动作分条件，航拍测试段 19 帧有轨迹但人员复核为零，旧金山湾事件复核风险峰值 0.350。优先补充多人交叉、微小目标、未举手和短时遇险训练样本。

13 段回归视频只有 3 个正例来源组、4 个事件、86.9 秒背景。旧模型存在历史测试图污染，缺少干净 B0。独立验收仍需至少 10 个正例来源组、30 个事件、5 小时背景、黄色召回至少 90%、红色召回提升至少 10 个百分点且区间下界大于零、误报不增加、配对延迟增量不超过 0.5 秒。现阶段不能宣称整体准确率提升。

## 六、复跑和核对

从 rewrite 根目录运行。下列训练命令写入新目录，复用本次已生成的训练集。候选配置引用本轮冻结权重。重新训练后需更新权重路径和哈希并重新运行评估。

```powershell
$py = (Resolve-Path '..\drone-rescue-detection\.venv\Scripts\python.exe').Path
$v = 'outputs/experiments/joint_1214'
$d = 'outputs/experiments/rescue_v2_1212'
$new = "$v/retrain"
& $py scripts/train_rescue_detector.py --initial $d/balanced/detector/weights/best.pt --data $v/detection/data.yaml --out $new/yolo --epochs 3 --batch 8 --lr .00025 --workers 1
& $py scripts/pretrain_motion_tcn.py --data $v/ssl/pretrain.pt --out $new/encoder.pth --epochs 18
& $py scripts/train_paired_motion.py --features $v/drills/features.pt --initial $new/encoder.pth --branch surface --out $new/surface.pth --device cpu --seed 42 --epochs 10
& $py scripts/train_paired_motion.py --features $v/drills/features.pt --initial $new/encoder.pth --branch aerial --relative --out $new/aerial.pth --device cpu --seed 42 --epochs 10
```

直接使用已训练候选。读取输出中的 graded.events，旧版 alerts 仅用于兼容。示例视频参与过训练，仅用于运行检查。

```powershell
& $py scripts/run_frozen_cooperation.py --config $v/research_candidate.json --graded --video data/external/rescue_v2_candidates/dvids/739126.mp4 --out $v/example.json
& $py scripts/run_frozen_cooperation.py --config $v/research_candidate.json --graded --manifest $v/check_manifest.json --out $v/check_direct.json
& $py scripts/report_joint_priority.py
& $py -m pytest -q
```

report.json 保存配对比较、数据量与未达标项，metrics.csv 为所有对照。双检测器集成在 23 段缓存重放时与原始推理一致。最终配置另抽 4 段原视频直接推理，733 条观测最大风险差 0，全部状态切换一致，详见 parity.json。
