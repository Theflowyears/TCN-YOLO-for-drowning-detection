> **[历史快照 / Historical Snapshot]** 本文反映 2026-12-16 `dual_v2` 阶段状态；最新进展、已知问题与整改结果请参见 [CURRENT_STATUS.md](CURRENT_STATUS.md)。

# 双系统救援识别研究版 · 2026-12-16

分支 codex/joint-rescue-v2，起点 dee2fac。**未通过，禁止作为救援确认依据。** 原默认配置 configs/cooperative_replay.json 保持不变。所有下述实验文件均在 outputs/experiments/dual_v2 下，属于本地文件，单独复制 Git 源码不会带走模型或证据。

## 复现与回退

在 rewrite 根目录使用 PowerShell。现有 .venv 使用本机兼容安装复制依赖并独立验证，requirements-rescue-cu126.txt 是本机版本记录，uv.lock 沿用原文件。尚未在空白机器重装验证。每次推理指定新输出路径。

~~~powershell
$py=(Resolve-Path .venv/Scripts/python.exe).Path
$o='outputs/experiments/dual_v2'
uv pip check --python $py
& $py -m pytest -q
& $py scripts/run_dual.py replay --out $o/replay-local.json
& $py scripts/run_dual.py joint --video data/external/rescue_v2_candidates/dvids/739126.mp4 --out $o/example.json
~~~

motion、semantic 可替代 joint 单独执行。分支分次解码同一输入，通过文件摘要、帧范围和帧率对齐，按帧时间同步，变帧率视频须先验证时间基准。首次两路顺序推理分别用时 292.81、345.93 秒，记录 4889、4857 次观测。详见 report.json。回放只重算决策，局部人员复查结果见 rechecked.json。打开 web-ui/dual.html 载入该文件，按片段查看轨迹、分歧和风险。算法判定不代表人工核实。

scripts/package_dual.py 生成 bundle。切换到包根目录，保留绝对路径 $py，设置 $env:TORCH_HOME=(Resolve-Path torch).Path，回放命令加 --config configs/dual_v2_portable.json。SHA256.json 记录原缓存和包内文件摘要，便携缓存只重绑定等价模型路径。包内无训练原片或盲测真值。回退时停止使用 run_dual.py，恢复原入口与 configs/cooperative_replay.json，包内用 cooperative_replay_portable.json。旧模型未覆盖。

### 数据接口

* 原视频推理使用 --manifest 指向 JSON 数组，每行仅含 video、video_sha256、start_frame、end_frame。路径相对清单，原片帧区间左闭右开，正式模式必填摘要。真值另存，按视频摘要与帧区间对齐。事件和框帧号相对片段起点，event_targets 按事件顺序存放帧号及归一化 xyxy 框。每行要求 annotation_source 为 publisher、roles_verified 为真，无事件段另需 verified_negative 为真。
* 登记库为 JSONL。每行必须有 group、source_sha256、frame、task、split、license、license_ok、reviewed、valid、annotation_source。检测数据另需 image_sha256 与有效框或明确空帧标记。运动数据需要 view、in_sequence，监督另需 track、role、label。派生关系与场次使用 parent_sha256、session_id、actor_session、duplicate_cluster、video_id。正式训练表只允许 train。检测、监督和自监督分别按清洁基线三倍及工程目标两者较大值校验。
* 封存时 --review 对应独立核查记录。由审查方提供配置规范化摘要 config、登记文件 registry_sha256、development 来源数组、metrics（字段见 scripts/dual_freeze.py 的 TARGETS 及两视角 prediction_drop）、reviewed、motion_heads_trained、parity_passed 和 tcn_contribution。封存时核对开发来源并绑定审核文件摘要。流程不能自动证明审核人身份。正式 B0 与候选均需按同一视频区间生成预测。
* 在本机另从便携包目录以 CPU 读取 743328 原片 [1801,1831)，A、B 分别输出 47 和 42 条观测。此项仅用于验证加载与推理入口。

## 诊断结论

* snapshot.json、inventory.json、originals.jsonl 和 tracks.jsonl 记录历史材料与来源核查。统一 921312 别名，Malta 保守合组。74286 条图像索引中 39291 条能按记录摘要定位。检测训练清单 7812 条仅 7807 张唯一图片，距离 16000 尚差 8193。沿用两套检测权重，未新增检测训练或证明检测指标达标。
* 2137 个运动窗口覆盖 9661 个不同原帧，894 个正窗口来自未核实候选。自动演练轨迹不能当作已确认遇险者。严格登记配额尚无签收，暂按检测 65403、监督 14400、自监督 125478 追踪，检测正式要求还需核对清洁基线三倍。
* T0 仅做历史诊断，单来源上限 15%，种子 42，10 Hz、16 步、32 维，水面 828、航拍 589 个样本。五折平衡准确率分别 73.64%、71.65%，AUC 分别 0.7951、0.7698。共享视频头 662 个样本，平衡准确率 76.99%，AUC 0.8547。数据未签收，不能当作正式分域成绩。额外温度与偏置校准使三路 Brier 均变差，未采用。见 calibration.json 和各 *_oof.json。
* scripts/build_dual_clips.py 和 scripts/check_motion_inputs.py 在两段录像、6 条人工轨迹上核对 33 个窗口，最大特征差 5.65e-16，双头最大概率差 0。未覆盖真实留组检测偏差。
* A 使用 YOLO26m、独立人员复核和运动双头，B 使用 YOLOv8m、独立跟踪与共享视频头。跨路按几何及运动代价一对一匹配，稳定匹配 1971 次、歧义 555 次，缺乏独立匹配真值。仅稳定有效证据参与 70/30 对数几率融合。B 内部红色仅供诊断，对外单路最高黄色。A 的持续确认不受 B 低分否决。船只上下文仅限制加速。409 次局部复查请求中 295 次支持人员存在，不能证明遇险。

| 23 段历史回归 | 黄色命中 / 9 | 黄色误报 | 红色命中 / 9 | 红色误报 |
|---|---:|---:|---:|---:|
| A | 5 | 96 | 0 | 4 |
| B 内部 | 5 | 20 | 1 | 4 |
| 联合 | 7 | 122 | 0 | 4 |

有效背景仅 127.27 秒。联合黄报事件外 92、错人 30，另有重复 5。红报事件外 2、错人 2，合计 1.886 次/分钟，全部由运动持续高分触发。去掉船只上下文未改善。阈值已能触发，正确事件仍无红色命中，不能计算配对延迟。历史 val/test 统一降级，禁止据此选型。experiments.json 记录 E00–E13，诊断对照与阻塞项分开。162 个预登记组合未搜索。

### 验证记录与失败归因

* scripts/verify_dual.py 重新解码 23 段录像。首次比较把内存坐标元组与 JSON 列表判为不同，保留记录 direct_parity_container_mismatch.json。按同一 JSON 格式再跑全量，A、B 完整观测摘要均与缓存相同，三种模式逐框、身份、匹配状态和事件一致，最大风险差为 0。见 direct_parity.json。该检查不包含事后的局部复核置信度。

* 原有测试为 detection 239 项和 rewrite 296 项。本次 rewrite 316 项通过，合计 555 项。浏览器测试加载 23 段复核结果并切换三种显示模式。
* scripts/dual_media_audit.py 从磁盘核验 39291 张唯一图片，其中 21794 张有标签摘要，17497 张逐框与索引比对。40 个视频原片的 SHA-256 均一致，共对应 52492 条帧索引，其中部分已导出图片，不能相加。逐帧画面对齐、近重复、授权和角色尚未核准。7807 张实际训练图有 3544 张与上述图片字节相同，其余 4263 张详见 unlinked_staged.txt，需要追溯其他库与派生关系。核查摘要见 media_audit.json。
* scripts/dual_attribution.py 在真值时段内按 IoU ≥ 0.30 单独排查。6 个事件没有合格高分，2 个同目标票数不足，1 个无有效人员复核。其中一例有 10 帧运动高分，但同轨迹 12 次观测中最多仅 4 票。另一例快速确认最多 1 票。先核查轨迹碎片和标签，不能用跨人的票数合并确认。此排查只解释区间内的证据，不改变正式事件计分。
* 保持检测、复核、关联和状态机不变，将运动动作分及风险归零。黄色命中从 7 降至 5，误报从 122 降至 29，红色误报从 4 降至 0。见 attribution.json。该对照仍保留 A 检测和关联，与完全移除 A 的 B 内部结果含义不同。

## 公开材料与独立验收

详见 gaps.json。[Lifeguard](https://github.com/Z5cc/drowning-detection) 的重建清单 82 个视频、111 段、2397.47 秒，第三方使用权及完整角色未核实。[UMOD-H](https://www.umod-h.com/dataset?id=164) 为水下视角，授权待核实。[MOBDrone](https://zenodo.org/records/5996890) 和 [SeaDronesSee](https://seadronessee.cs.uni-tuebingen.de/wacv23_SeaDronesSee_tracking) 既有材料已使用。DVIDS 16 段共 2907 秒，缺发布方提供的事件及角色轨迹。均不计入盲测。缺 30 个事件、10 个独立正例来源组和 18000 秒可信背景。

[海岸搜救跟踪](https://www.mdpi.com/2504-446X/10/2/146)、[开放水域无人机识别](https://www.mdpi.com/2504-446x/10/5/374) 和 [无人机定位研究](https://arxiv.org/html/2604.18088v1) 的数据声明均要求向作者申请。未向外发送申请，未核实角色与事件，不计入配额。

1. 优先核查演练角色、错人和无声漂浮，补齐原片、场次、人物、时间、框、授权、重复簇及独立拍摄组。隔离历史回归，留出全新开发组和无人机盲测组。外部保管真值，本机程序的摘要检查不能替代独立保管和权限隔离。
2. 先重建清洁 B0。按来源留出生成 YOLO 轨迹，scripts/paired_tracks.py 检查与人工轨迹的配对，优先分解漏检、错人、动作分低和持续条件失败。尚无合格轨迹，暂停 E03、困难负样本训练和 32 步扩窗。T0 达标后再复核 123、2026 两个种子。
3. 仅用新开发集和冻结 B0 执行 scripts/select_dual.py。独立真值保管方给出摘要后，用 scripts/dual_freeze.py 检查正式模型卡、数据登记、来源隔离和 B0 预测。run_dual.py blind 仅接受无标签清单与封存文件，evaluate 在冻结后单独加载预测、标签和预测封条。当前诊断配置禁止正式盲测。开封失败须归档并换来源，禁止复调。未开展真实盲测、独立统计签收或上线。
