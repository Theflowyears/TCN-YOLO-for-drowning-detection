# V3 冻结与一次性盲测

## 当前可复现的验证

在完整研究仓库运行以下命令。交付压缩包只包含演练报告，历史视频及分支缓存保留在本机。

~~~powershell
$root='outputs/experiments/dual_v3'
.venv/Scripts/python.exe scripts/run_v3.py evaluate --rehearsal --out "$root/evaluation/new_rehearsal.json"
~~~

演练只读取 E14、E19、E25_clock、E26 及历史回归标注，核对两路缓存 SHA-256，重算 23 段的三套轨迹并与 E26 逐条比对。B0 位置使用 E14 历史参考，正式清洁 B0 尚未生成。原始告警用于计分，实际送达量单列。此批只有 5 组正例、9 个事件、约 127 秒背景，独立验收贡献为零。

| 诊断对象 | 黄命中 | 黄误报 | 红命中 | 红误报 |
|---|---:|---:|---:|---:|
| E14 历史参考 | 7 | 122 | 0 | 4 |
| 运动系统 | 5 | 73 | 0 | 1 |
| 视频系统内部判定 | 5 | 16 | 1 | 2 |
| 联合原始告警 | 7 | 98 | 0 | 1 |
| 联合送达通知 | 7 | 94 | 0 | 1 |

B2 内部红色只用于分析。联合原始黄色错人 26 次、重复 9 次。送达黄色错人 24 次、重复 9 次。E26 的跟踪关联与早期 E19 回放不同。旧报告中的 95 次黄误报不能和本表互换。两版红色共同命中为零，确认延迟增量无从估计。分组配对 Bootstrap 的红色召回差为 0，95% 区间为 [0,0]。无联合增益证据，不切换默认配置。

## 正式流程与边界

正式运行需要完整研究仓库、清洁权重、来源分区、固定依赖和独立保管设施。所有输出指定 dual_v3 下的新路径。三个阶段由不同进程运行。研究配置与当前历史数据无法进入正式流程。系统不会自动改写默认配置。下列文件名是接口示例。

~~~powershell
$python='.venv/Scripts/python.exe'
$root='outputs/experiments/dual_v3'
& $python scripts/run_v3.py freeze --environment
& $python scripts/run_v3.py freeze --manifest inventory.json --out "$root/evaluation/E33.json"
& $python scripts/run_v3.py blind --seal "$root/evaluation/E33.json" --receipt inference.json --receipt-sha256 $inferencePin --device cuda:0 --out "$root/evaluation/pred"
& $python scripts/run_v3.py evaluate --seal "$root/evaluation/E33.json" --manifest "$root/evaluation/pred/index.json" --receipt score.json --receipt-sha256 $scorePin --inference-receipt inference.json --baseline B0.json --labels publisher.json --out "$root/evaluation/verdict.json"
~~~

### 冻结清单

inventory.json 的每个键对应包含 file 和 sha256 的对象，路径相对清单文件。读取前后核对摘要。以下九项均须提供。

| 键 | 文件内容 |
|---|---|
| split | V3 split 生成的冻结登记。盲测源使用 view=aerial、seen=false，并由原文件、场次等关系确定规范组 |
| registry | 逐原帧训练 JSONL，须通过 dual_freeze.registration、签收目标和自监督分配检查 |
| config | 清洁 V3 K5、motion32_mask_v3、10 Hz 双分支配置，diagnostic_only=false，带按模型摘要索引的 training_cards |
| review | dual_freeze.prerequisites 的组件验收材料及下列附加证据 |
| development | v3_select 使用的开发清单，原始缓存、策略选型所用配置和 B0 预测均须可核对 |
| selection | select 的完整输出。重新运行分组留出选型并比较 162 组结果及所选策略 |
| videos | 无标签数组，每段包含 video、video_sha256、start_frame、end_frame。原片半开区间不得重叠 |
| baseline_config | 原架构 B0 的冻结清单，含 policy、weights、partition_sha256、registry_sha256、frozen、lineage_verified、diagnostic_only。weights 每项有 path、sha256，开发 B0 的 config_sha256 应与其规范 JSON 摘要相同 |
| environment | freeze --environment 输出的 JSON |

review 的 baseline、initial_verified 均按 detector、supervised、self_supervised 分列。semantic 含 baseline、initial、windows。附 tracking_passed、source_balance_passed、independent_access_verified、automatic_labels_excluded。blind_inventory 只接受汇总依据，含 events、positive_groups、background_seconds、publisher_only、videos_sha256。不得把目标标签附在任何推理输入中。冻结记录保留文件索引、配置、分区、环境、评分规则与代码摘要，所指原始资料由保管方独立留存。

### 保管交接

保管方须独立保存原始发布方标注和不可重复开封记录。推理账号不得有真值读取权限。推理和评分收据摘要从受信的独立渠道交接。SHA-256 用于文件一致性校验，单机程序无法证明外部身份、文件系统权限或防止管理员删除开封记录。不得自行生成收据充当独立保管证据。

两份收据共同字段为 phase、audit_id、custodian、access_isolated、freeze、labels。freeze 和 labels 分别是冻结文件及发布方标签文件的 SHA-256。第一份 phase=inference。第二份 phase=score，另需 inference_receipt、prediction_index、baseline_predictions 三个文件摘要。B0 由独立冻结的原架构在相同视频区间生成。评分前核验 B0 的配置、分区、训练清单、冻结及未复用标记，核验两路原始缓存并重算联合输出。无 B0 时不能进行相对验收。

标签使用原片摘要、起止帧与预测逐段对应。每段 annotation_source=publisher，roles_verified 和 background_verified 为真。无事件段还需 verified_negative 为真。events 使用片段内相对帧半开区间，event_ids 为规范组内不重复的发布方事件编号，event_targets 按事件给出有序的相对帧和归一化 xyxy 框。禁止自动生成角色。每个事件只计一次，IoU 至少 0.30，并发目标一对一。按独立来源配对重采样 2,000 次，种子 42。

确认预测与文件摘要后，程序在 evaluation/opened 排他创建原片、规范组和标签摘要的开封记录，然后解析真值。开封后发现标签错误也保留标记。未通过的批次登记为 regression_only。只有外部保管真实有效时才可引用独立验收结果。测试使用临时合成夹具验证协议与评分数学，未提供任何正式盲测证据。
