# V3 资料搜集与申请草稿 · 2026-12-17

所有获取内容仅放在 outputs/experiments/dual_v3/acquisition，未获人员角色、时间及场次签收。正式训练、盲测新增均为零。未发送邮件、未接受协议。

## 可复现搜集

在 rewrite 根目录使用 .venv/Scripts/python.exe 执行以下命令。

- scripts/v3_sources.py discover 读取 [Commons 的户外泳姿](https://commons.wikimedia.org/wiki/Category:Videos_of_humans_swimming_outdoor)、[室内泳姿](https://commons.wikimedia.org/wiki/Category:Videos_of_people_swimming_indoor)、[冲浪](https://commons.wikimedia.org/wiki/Category:Videos_of_surfing) 等类别筛选出的 36 条文件记录。sources.json 保留原链接、作者、许可、版本、大小及 SHA-1。acquire 默认尝试原片，支持分段续传及完整校验。遇到 429 已停止，等待提供方允许再继续，未获取原片。首次尝试中有四条 OGV 因 application/ogg 被跳过，后续已修正识别。
- scripts/v3_sources.py acquire --provider sea --count 5411 --seconds 540 读取 [SeaDronesSee v2 训练集镜像](https://huggingface.co/datasets/dronefreak/SeaDronesSee/tree/234db521d5be5f2509f55bf67a1200885f4cb103)。[发布方仓库](https://github.com/Ben93kie/SeaDronesSee#license)与镜像卡均标记数据 CC0 1.0，代码 MIT。建议引用 Varga 等的原论文。全镜像 7,419,291,511 字节，本地未同名的训练对 4,507,704,928 字节。仅拉取 train。按本地 SeaDronesSee 与 V2 候选文件名排除已知 ID，得 5411 对候选，分散取样。每张图及其 YOLO 标签分别校验和记录摘要，重跑复用已核验文件。类别 0 为泳者，1 船，2 水上摩托，3 救生设备，4 浮标。不能据此推断遇险。已下载结果见 sea/manifest.jsonl、sea/report.json。另运行 scripts/v3_sources_similarity.py 与本地 Sea、V2 训练图和同批既有图进行 dHash64 近重复筛查。距离 ≤4 只标记候审。尚须检查训练暴露、原片与分区隔离、相邻帧和多人身份。续传使用同一条 5411 对命令。限时只停止派发新任务，剩余请求完成后再汇总。
- scripts/v3_sources.py acquire --provider malta --count 3 对 [SWIM2 第一卷](https://zenodo.org/records/19882319) 和 [第二卷](https://zenodo.org/records/19912136) 检查 CC BY 4.0 与是否分卷。共 68,886,769,905 字节。尝试以字节范围及 CRC 校验取得未使用的水面视角成员。分卷目录请求被拒，未计新增。后续需按原始场次核实，与既有 Malta 保守合组。
- scripts/v3_sources.py deduplicate 更新 Commons 摘要并合并现有海事审计结果，status 查看状态。下载限额不改变 25 GiB 预留空间。
- [Lifeguard](https://github.com/Z5cc/drowning-detection) 原片权属未核实，[UMOD-H](https://www.umod-h.com/dataset?id=164) 水下场景与许可待核实，[MOBDrone](https://zenodo.org/records/5996890) 已有原片。新增 [DVIDS 急流训练候选](https://www.dvidshub.net/video/1010786/enduring-partners-2026-swift-water-rescue-training) 页面请求 403，尚未核实许可和人员标签。

## 数据申请草稿

三项研究的数据可用性声明均需联系作者。收件人根据论文标注，未核实的邮箱不推测。下列英文与中文版本择一使用。发送前需由发件人补充姓名、机构、研究授权与保管期限。

### 1 · 海岸跟踪

[UAV-Based Visual Detection and Tracking of Drowning Victims in Maritime Rescue Operations](https://doi.org/10.3390/drones10020146) · DOI 10.3390/drones10020146。通讯作者 Long Ngo、Asanka Perera，联系入口为[发布页作者栏](https://www.mdpi.com/2504-446X/10/2/146)，未查证邮箱。

**主题：海岸搜救跟踪研究数据申请**

Ngo、Perera 老师您好！我们正在研究无人机水域救援中的多人跟踪与遇险判断。能否申请贵研究中可共享的脱敏 RGB 航拍序列、人员框与匿名轨迹编号、遇险区间、角色、正常背景和场次划分？我们希望将模型训练与独立评估来源隔离。请告知使用范围、署名和审批流程。拟限获准成员在受控存储环境中使用，不对外分发，按约定期限删除。感谢考虑。

**Subject: Request for coastal UAV tracking data for rescue research**

Dear Dr Ngo and Dr Perera, we are studying swimmer tracking and distress recognition from drones. Could you share de-identified RGB sequences, person boxes and anonymous tracks, event intervals, roles, verified background and recording splits? We plan to separate training and evaluation by session. Please advise on permissions, attribution and approval. We propose restricted storage for approved researchers, no redistribution and deletion at the agreed deadline. Thank you.

### 2 · 开放水域

[Research on Real-Time Drowning Detection in Open Water Using Unmanned Aerial Vehicles and Artificial Intelligence Image Recognition](https://doi.org/10.3390/drones10050374) · DOI 10.3390/drones10050374。通讯作者 Shun-Yuan Cheng，联系入口为[发布页作者栏](https://www.mdpi.com/2504-446x/10/5/374)，未查证邮箱。

**主题：开放水域无人机时序识别数据申请**

Cheng 老师您好！我们拟比较运动时序模型与独立视频分类模型。能否提供可用于研究的脱敏连续录像、帧率、拍摄高度、逐人目标框、泳者与救援角色、异常行为起止时间及无异常对照？若训练与独立评估许可不同，烦请分别说明。拟仅授权研究成员访问，限制本地存储，不再分发，按协议到期删除。请告知所需申请材料。感谢！

**Subject: Request for open-water UAV sequences and event annotations**

Dear Dr Cheng, we are comparing motion and video models for swimmer monitoring. Could we apply for de-identified continuous recordings with frame rates, altitude, person boxes, swimmer and rescuer roles, event boundaries and verified negative intervals? Please distinguish training from evaluation permissions and advise on application requirements. We propose restricted local storage for authorized researchers, no redistribution and deletion on expiry. Thank you.

### 3 · 无人机定位

[Autonomous Unmanned Aircraft Systems for Enhanced Search and Rescue of Drowning Swimmers: Image-Based Localization and Mission Simulation](https://arxiv.org/html/2604.18088v1) · DOI 10.48550/arXiv.2604.18088。通讯作者 Sascha Emanuel Zell，论文列明 Sascha.Zell@b-tu.de。

**主题：无人机泳者定位真实影像与来源信息申请**

Zell 老师您好！我们希望评估小目标检测及轨迹在无人机搜救中的连续性。能否申请真实湖面原始序列、泳者框、场次及相机信息，并提供区分合成与实拍素材的标记？若有角色、事件及背景标签，也请说明可用性。我们拟将合成数据与真实评估资料分开，仅获批成员可访问受控副本，禁止再分发，按约定删除。请告知授权条件与申请流程。谢谢！

**Subject: Request for real UAV lake sequences and provenance records**

Dear Dr Zell, we are evaluating small-target detection and track continuity in drone rescue footage. Could we request original lake recordings, swimmer boxes, session and camera metadata, and flags distinguishing real from synthetic images? Are role, event and background labels available? We would separate synthetic material from real evaluation, restrict access to approved researchers, avoid redistribution and delete data as agreed. Please advise on terms and application procedures. Thank you.

## 12 月 17 日增量核查

续传新增 250 对，共 1,903 对，约 2.006 GB，含 4,930 个泳者框，1,201 张图片有泳者。队列剩余 3,508 对，本轮未出现下载失败。与既有 Sea 目录比较无完全重复，扩大至本地 11,326 个历史文件（含 V2 检测训练集）后命中 3 张完全重复，剩余 1,900 张按字节唯一。其中另有 1,062 张疑似近重复，838 张未触发筛查规则，全部仍待审。见 sea/screened.jsonl、sea/similarity.json 和 sea/near_candidates.json。标题为 rgb、multispectral 的来源记录不能直接认作独立拍摄组。后续每轮完成后按顺序运行 scripts/v3_sources_similarity.py 及 scripts/v3_sources.py deduplicate 更新跨库报告。

## 追加下载批次

统一命令为 scripts/run_v3.py acquire --provider kaggle。分段校验 Content-Range、ETag、ZIP CRC，完整下载后保存 SHA-256 与平台元数据。scripts/v3_kaggle_audit.py 可以离线复核，仅读训练分区图像和标签，不执行包内模型或脚本。下载量与有效监督数量分开统计。

| 公开条目 | 训练图 | 实际用途与限制 |
|---|---:|---|
| [Deep Rescue](https://www.kaggle.com/datasets/deeprescue/drowning-dataset) | 9,990 | 遇险标签 10,603 框。归并 Roboflow 后缀后 2,067 个图名。平台标 CC0，归档标 Unknown，隔离待核。 |
| [SARD](https://www.kaggle.com/datasets/nikolasgegenava/sard-search-and-rescue) | 4,041 | 5,229 个人体框。切片版，原归档未明确许可，不能当水域行为真值。 |
| [YOLO drowning](https://www.kaggle.com/datasets/nvbangg/yolo-drowning-dataset) | 8,565 | 平台标 MIT，2,009 个遇险框和 10,583 个非遇险框。仅供池内视觉诊断，场次和身份待核。 |

三包合计 3,267,910,809 字节。按归档原始字节与旧检测训练图、SeaDronesSee 新库及前序包比对，无完全重复，多次增强、裁切及相邻帧仍可能同源。没有新增盲测真值。另排除 [bhushankumarkashyap/drowning](https://www.kaggle.com/datasets/bhushankumarkashyap/drowning)，其实际目录为 Active、Sleep、Yawn。

水下诊断使用 [Figshare UDDD v2](https://doi.org/10.6084/m9.figshare.29497235.v2) 的训练图，许可参考 [DataCite](https://api.datacite.org/dois/10.6084/m9.figshare.29497235.v2)。各类别均有 1,496 张。类别分别落在不同编号区间，按类分块并留间隔的验证无法证明跨来源性能。

### 第四包与连续性检查

[HydroVigilance](https://www.kaggle.com/datasets/usman34/hydrovigilance-uav-flood-vision-dataset) v1 新增 48,991,148 字节、627 张训练候选图。页面将 1 标为求救、3 标为救援人员，包内 data.yaml 和 classes.txt 顺序相反。隔离 265 个 ID 1 框和 209 个 ID 3 框，保留原始编号。其余 623 个遇险框、882 个正常框仅作候选。四包共 3,316,901,957 字节，23,223 张训练区图片。文件级去重不能排除同源切片与增强。

运行 scripts/v3_pool_teacher.py 后运行 scripts/v3_pool_check.py。泳池包按文件名编号仅匹配 416/12,471 次，最长连续 4 步，无法证明真实时间顺序。五折按文件名前缀留出的平均平衡准确率 93.80%，仅用于图像诊断。307 条原片轨迹中，122 条有身份冲突或多人竞争，150 条人员证据不足，29 条偏负，5 条不确定，1 条前后不一致。没有轨迹同时通过既有角色判断和泳池复核。各折共享训练来源，投票不能视为独立真值。禁止将这些分数写入 TCN 监督标签。冻结包只附诊断报告和代码，不分发原片。

### DVIDS 连续录像与运动 TCN 对照

本轮登记 24 个 DVIDS 公共领域录像编号，包括 [海上救援泳员训练](https://www.dvidshub.net/video/905270/coast-guard-conducts-rescue-swimmer-training-off-west-coast-florida)、[水中生存测试](https://www.dvidshub.net/video/918418/b-roll-day-1-combat-water-survival-test-during-2024-best-warrior-competition)。发布页、日期、VIRIN、文件编号和媒体地址见 acquisition/dvids/manifest.json。876595、1009583、925806 与旧库 SHA-256 一致，已排除。净新增候选 21 段、2,363,680,579 字节、90,375 原始帧、2,142.89 秒。无逐人事件标注，不计入盲测或监督训练。

从 rewrite 仓库使用项目环境依次执行

    .venv/Scripts/python.exe scripts/run_v3.py acquire --provider dvids
    .venv/Scripts/python.exe scripts/v3_dvids_motion.py
    .venv/Scripts/python.exe scripts/run_v3.py pretrain --expanded --seed 42

需要已有 E23b 输入、原录像及本机预训练检测器。YOLO26n 与 K5 仅生成自监督诊断缓存，线上检测器不变。提取连续 16 步且未重复使用原帧的窗口。尺寸路由不能证明视角。E23c 只向 E23b 训练折追加轨迹，保持验证组和输入不变。使用相同原始训练折拟合岭回归，从冻结编码器前 15 步预测第 16 步特征。标准化参数来自原始训练折。按折平均绝对误差，越小越好。此实验不验证遇险行为分类能力。按录像编号分组尚不能保证场次和人员完全独立。

首轮对照运行种子 42、123、2026，每个种子 5 折、18 轮。通过 scripts/v3_ssl_summary.py 汇总。21 段原片中 18 段产生 367 个窗口，共 5,872 个唯一采样帧。来源占比限制后，五个训练折分别增加 3,120、3,200、2,960、2,960、2,960 帧，各折不能累加。扩充前后平均误差从 0.586526 变为 0.587609，恶化约 0.18%。种子 2026 的五折全部退步。拒绝直接替换编码器，保留 E23b 和 E23c 诊断对照。该指标仅是自监督运动表征检查，无法推断遇险告警召回。

scripts/v3_water_context.py 复用固定版本 CLIP，分别检查每个新窗口第 1、8、16 个观测的两倍局部区域。三次同时偏向水中类别且余弦相似度差大于 0.01 才标记 consistent_water。三次均反向且差值超过 0.01 时标记 likely_other。其余为 uncertain。该标记仅用于诊断场景混杂，不能确认身份、遇险、正常行为或水面视角。

### E23d 水中场景筛查对照

用 scripts/v3_context_audit.py 按原片、轨迹及原始帧核对实际采样。367 个窗口中 139 个持续偏向水中，140 个不确定，88 个持续偏向其他场景。E23c 每个训练折中均含 58 个偏向其他场景的新增窗口。E23d 只保留原已抽中的持续水中新增窗口，各折分别增加 67、68、63、63、63 个，保留原有 E23b 全部样本，不补抽。运行 scripts/run_v3.py pretrain --water-only --seed 42，另两个种子为 123、2026。

| 种子 | E23b 原始 | E23c 直接扩充 | E23d 场景筛查 | E23d 相比原始改善折数 |
|---|---:|---:|---:|---:|
| 42 | 0.599330 | 0.592795 | 0.588319 | 4/5 |
| 123 | 0.576672 | 0.574863 | 0.564266 | 5/5 |
| 2026 | 0.583575 | 0.595170 | 0.578471 | 3/5 |
| 平均 | 0.586526 | 0.587609 | 0.577019 | 12/15 |

跨种子平均后五折均改善，下一步运动预测平均绝对误差相对降低 1.62%。筛查同时缩小了训练量，不能单独归因于场景质量。E23d 仅保留为后续有监督实验的初始化候选。没有更新默认权重或告警策略。当前独立盲测尚缺 30 个发布方标注正例、10 个正例来源组和 18,000 秒核实背景。

### E23e 增量水域训练与复核

本轮新增 DVIDS 下载目录为 acquisition/dvids_extra，提取目录为 pretraining/dvids_extra。scripts/v3_extra_water.py --follow 逐片检查原始摘要、轨迹包和场景票。运行中的报告可能比轨迹提取少几条，按 water_summary.json 的 source 摘要判断是否追平。每条录像的缓存保存在 water 目录，核对时重新计算每个窗口的三次场景票判定。旧 E23d 筛查脚本继续使用冻结版。

本次固定 pretraining/E23e/intake.json，11 条录像共 321 个不重叠窗口，其中 122 个持续偏向水中，111 个不确定，88 个偏向其他场景。只有前者进入本次自监督诊断。每折在 E23d 原有训练数据上增加相同的 8 条录像、122 个窗口和 1,952 个唯一帧，验证组和下一步运动预测评估样本固定为 E23b。使用同样的 18 轮训练。未证实所有来源的独立场次，不能计入正式训练或盲测。

| 种子 | E23d | E23e | 改善折数 |
|---|---:|---:|---:|
| 42 | 0.588319 | 0.584432 | 4/5 |
| 123 | 0.564266 | 0.573081 | 2/5 |
| 2026 | 0.578471 | 0.579890 | 2/5 |
| 平均 | 0.577019 | 0.579134 | 8/15 |

scripts/v3_ssl_extra_audit.py 重载权重，复建添加的样本，重新计算相同探针上的误差。以折和种子等权平均，标准化下一步运动 MAE 增加 0.37%。每个来源内对窗口与种子平均，13 个留出来源中仅 3 个改善。样本极少的来源存在较大波动。拒绝用 E23e 替换 E23d。该试验无法证明分类能力变化，继续隔离行为标签与原始模型权重。后续应优先补齐独立角色和行为时间证据，避免只靠扩大同类游泳素材重复训练。

### DrownAI 本地样本核查

[作者项目](https://github.com/JianJiaXian/DrownAI)提供的演示视频与本地两个目录的样本分开登记。scripts/v3_drownai_audit.py 校验 100 张图片摘要，逐张与 exercise.avi 全部 205 帧的 64×48 彩色缩略图比较。没有完全相同的缩略图，所有配对中最低像素平均绝对差为 33.234375，取值范围 0 至 255。该检查不能排除重新裁切或其他变换。抽看本地 normal 目录可见室内走动，drown 目录含多人同框和镜头遮挡，目录名不能确定具体人员和事件时间。仅隔离这份本地样本，未对作者完整数据库作推断。报告位于 reports/drownai_sample.json。

## 泳池与救援候选的隔离审计

在仓库根目录执行 `scripts/run_v3.py acquire --pool` 获取并核验录像，已有录像可用 `audit --pool` 复核。这两个入口只读取媒体和元数据，不调用检测器。独立的 `pretrain --screen-pool` 只提取候选轨迹与水面证据，涉及模型推理。

31 条 DVIDS 记录中下载并核验 22 段，8 条已知或保留，1 条远端返回 404。对照先前 111 段录像检查画面指纹。与保留视频 743305 同制作批次的 12 段全部隔离。余下 10 段共 45,483 帧、1,122.249 秒，含一对同批次录像，尚缺逐人事件标注。不得将录像数视为独立场次数。

`scripts/run_v3.py audit --swimmer-masks` 对本地分割包核验 SHA-256、RGB 像素、标注几何与跨分区重复。验证分区只读图像，不解析标签。Kaggle 元数据列 CC0，归档内 data.yaml 和说明列 CC BY 4.0，类别名仅为 0、1。所有材料保持隔离。

3,693 张训练图中，2,678 张有非空且通过基础几何检查的标注，1,015 张为空。空标注没有可靠的正常行为含义。训练图字节及解码像素均无完全重复。172 个文件名前缀有多个版本，其中 20 个前缀内发现 52 对近似图像。该筛查只比较同名前缀下的 32×32 RGB 缩略图，平均绝对通道差不超过 2，仅用于排查重复。训练和验证分区没有完全相同的像素，但 rip-drone-footage_mp4 在两个分区分别出现 9 和 56 次，暂按可能同源处理。两批均未增加正式监督和独立盲测配额。

## SeaDronesSee MOT 航拍身份诊断

[发布页](https://macvi.org/dataset) · [固定版本镜像](https://huggingface.co/datasets/ObjEarth/ObjEarth-Data/tree/5fb68ef5493b6e3df5032164acc741870ca0a54e/SeaDronesSee/MOT)

仅使用训练分区。镜像许可提示 CC BY-NC 4.0，内嵌许可信息不明确，保留研究隔离，不随包分发原片。通过 ZIP 目录及字节区间读取目标 JPEG，检查 CRC 与文件摘要。27,259 张训练图来自 20 段视频，146 条人员轨迹。排除人员编号重复的 4 帧，按连续 64 帧多人覆盖择段，同分取最早。18 段共取 1,152 帧，680,984,304 字节。未读取验证或测试标签。

本地比对覆盖 16,737 张参考图。12 段与 V2 训练图片存在完全重复，共 19 帧，波及全部三个拍摄日。按拍摄日严格隔离后没有独立样本。相似图筛查仅作风险提示。此批仅用于诊断定位、跟踪与身份关联，未提供遇险角色和事件区间。正式数据与盲测增量均为零。证据见 acquisition/sea_mot/overlap.json 和 tracking/sea_mot/exposure.json。

## 泳池多人采样扩展

pretraining/concurrent/rescue_pool 中 10 段视频来自 9 个制作批次。旧采样复算 10/10 一致。并行保留不同人员后窗口从 211 增至 333，去重原帧从 3,376 增至 3,501，三次裁切均支持水中场景的唯一原帧从 1,776 增至 1,915，其中同帧多人从 0 增至 417。仍需排除历史训练重叠与错人，自动场景分数不提供人员角色真值。

## ComplexSea 原图复查

[发布方记录](https://data.mendeley.com/datasets/28zjh6bmjv/1)的训练分区列出 1,992 张图。项目历史下载脚本 outputs/joint/sample_complexsea_train.py 仅选择数字文件名的图标对，历史清单列出 135 对，实取 128 对。逐文件重新核对 data/external/complexsea_train_sample/source.json 后，128 个图像 SHA-256 全部一致，标签共 486 行，128 张路径均已出现在 dual_v2/unique_train.txt。此次新增为零。官方元数据可访问，训练包 3,996,447,328 字节，摘要与旧清单一致。分段下载返回 403，原有读取器也未获得所请求区间。未取得其余文件的来源和衍生关系，不能将差额直接计为新增原图。

## 第三检测器的多人复核

scripts/run_v3.py audit --pool-person 对两个采样方案采用同一批 YOLO11m 输出。仅复核水中场景，允许 16 帧中最多 4 帧缺少独立人员支持，要求 IoU 至少 0.30。只要一个跟踪框对应多人或一个人员框被多条轨迹争用，即排除整个窗口。旧采样 84 窗口、1,344 帧，多人采样 113 窗口、1,459 帧。二者相差 115 个唯一帧，窗口数量不能直接乘以 16 换算增量。定位复核不能证明遇险角色。

## SWIM2 实际视角与训练窗口追溯

运行 `scripts/run_v3.py audit --swim2-domain`。本地 23 份文件按 SHA-256 合并为 20 个视频，再按运动员、日期、泳姿和拍次归并为 16 个拍摄键。冻结 CLIP 每片抽 5 个时点，视角分差至少 0.01、至少 4 票一致且无反对票。11 个 Under 片段一致，仅保留为候选。9 个 Above 中 8 个不确定，P001 仰泳 010 的 5 票均指向水下，抽帧检查也支持水下。这 9 个全部隔离。

从 V2 航拍实际输入的 267 个负窗口追溯到 3 个泳池录像的 88 个窗口，其中 76 个与疑似固定设施重合，涉及 712 帧，另 12 个未解决，涉及 174 帧。两类帧数不可直接相加。全部 88 个排除。水面输入未发现 Malta。早期 329 个窗口是候选范围。按文件摘要和派生关系隔离已接触素材。详见 acquisition/malta/domain 下的 report.json 和 lineage.json。

## Lifeguard 逐框与分区审计

David Nicklaser (2024), [Drowning Detection via Real-Time Spatio-Temporal Action Localization](https://github.com/Z5cc/drowning-detection/tree/b75850a26cc8e6b255bd09ffb26c333adce4fa2a)。将 [固定版本归档](https://codeload.github.com/Z5cc/drowning-detection/zip/b75850a26cc8e6b255bd09ffb26c333adce4fa2a) 放在 outputs/experiments/dual_v3/acquisition/lifeguard/source.zip 后运行 `scripts/run_v3.py audit --lifeguard`。校验归档 SHA-256 和 CRC，只解析 CSV/XML，交付包仅含统计报告。

111 个清单条目对应的发布库实际有 91 个 XML，覆盖 62 个原视频编号、48,070 个导出帧、24,506 个 drown 框及 75,096 个 swim 框。55 段含 drown，画面存在该类的连续区间共 73 个。1,190 帧同时有多个 drown，8,968 帧两类共存。导出框全部标为 manual，发布说明却明确包含 CVAT 自动插值，缺少关键帧和人员编号字段。无法由区间数推算独立人员事件。默认训练与测试划分共用 3 个原视频编号，九折各有 3 至 6 个重叠。标注和第三方视频复用权限尚未核实。全批只作结构审计，不计入监督或盲测。

## AI Drone Lifeguard v6 与项目训练清单的交叉核对

`scripts/run_v3.py audit --ai-drone` 读取相邻 detection 仓库的 [AI Drone Lifeguard v6](https://universe.roboflow.com/ai-drone-lifeguard/ai-drone-lifeguard/dataset/6) 导出，随包 README 标为 CC BY 4.0，训练部分对原图生成三份增强。审计结果保存在 reports/ai_drone_v6.json。

1,309 张导出图片的摘要各不相同，按去掉 Roboflow 后缀的文件名仅得 645 个候选组。训练分区 321 组各三份、3 组各六份，跨分区同名 7 组。同名仅提示待核查的来源关系。冻结的 7,807 张 YOLO 训练图中，1,021 张与本批完全相同，来自原训练分区 878 张、原验证分区 143 张。对应 464 个候选组。其余 288 张中另有训练分区 94 张、测试分区 7 张和已使用文件同组。全批不新增正式配额，不用原有分区直接评估。

项目实际的 joint_1216 水面验证 285 张、航拍验证 162 张与上述 7,807 张训练图和 1,309 张导出图的字节级重叠均为零。不能由此排除重编码、裁切或同场次重合。

### MOBDrone 检测关键帧来源暴露

160 个 PNG 的 SHA-256 互不相同，以文件摘要排重仍会漏掉历史 JPEG 和裁切。审计脚本从 V2 的 7,807 条训练图路径中识别 893 条带 DJI_0915 拍摄编号与帧号的记录，归并 0007_40m 与 0007_40，保留分段后缀。本轮训练的 132 帧与留出的 28 帧全部来源于 V2 已接触的录像，1 个训练帧的原始帧键直接重合。新实验从 COCO 初始化，只能与相同初始化对照。禁止作为 V2 独立验证或盲测。

全图 dHash 距离不超过 4 的旧库候选覆盖本轮 159 帧。诊断训练与留出之间有 521 个近似对，其中全图 dHash 完全一致的有 10 对。对每一对在留出人员框相同位置进行 1.6 倍方形裁切，缩放到 48 像素后比较 RGB 三通道平均绝对差，最小约 3.58 灰度级，没有逐像素相同的目标块。此测量只用于排查全图哈希碰撞，不能排除同场次和邻帧泄漏。报告在 detector/mob_keyframes 下的 similarity.json 和 exposure.json。

## Hydro-Knight 与 Lifeguard 同源和时间标注核查

[Hydro-Knight 固定版本](https://github.com/nickpearlstone/Hydro-Knight/tree/65fb7ae8a1a6a81b194a98b48a3334f6c6cf6a31)与 [Lifeguard 固定版本](https://github.com/Z5cc/drowning-detection/tree/b75850a26cc8e6b255bd09ffb26c333adce4fa2a)。前者归档清单和审核元数据，后者使用已有 XML。未下载视频，仓库的许可不代表第三方视频可用于训练。先准备前述 Lifeguard 固定归档，再执行以下命令。

~~~powershell
python scripts/run_v3.py acquire --pool-link
python scripts/run_v3.py audit --pool-link
~~~

Hydro-Knight 索引包含 74 条记录，66 条标记遇险，4 条正常，4 条未标。51 条有受救人员位置点，39 条有模型辅助记录，其中 34 条审核标为 good，5 条为 not_good。剩余记录的标注方法不能从缺少辅助记录推断。定位点缺少框宽高和连续人员编号。所有事件只做元数据审计。

Hydro-Knight 覆盖 70 个不同 YouTube ID，Lifeguard 的 CSV 覆盖 82 个，重合 55 个。能匹配实际 XML 的有 53 个视频，涉及 81 个裁切片段。保留起始时间的小数，按每秒 30 帧计算首次出现 drown 框的时刻，再与同一视频事件开始时刻比较。19 段时间不相交，14 段没有遇险框，38 段在片头已有框或外部事件已开始，无法观察完整起点。其余 10 段中，6 段差值绝对值不超过 1 秒，4 段的首框提前约 2.55 至 8.01 秒。仅作时间线筛查，不能据此判断是否同人，也不能证明标注独立。Hydro-Knight 的 README 提到其评估引用了 Nicklaser 的起点信息。

脚本将接触过的 97 个 YouTube ID 归并到 scripts/v3_pool_exposure.json，对开发与盲测登记检查 URL、父视频 ID、来源字段、文件名和已登记原片信息。完全移除来源信息的转码无法靠文件名识别，仍需原片证据。非 YouTube 的泳池摄像头不计入 97 个编号。审计报告为 acquisition/hydro_knight/report.json，训练及盲测新增均为零。

## 第四项数据申请草稿 · ODIV，未发送

[Weakly supervised learning for drowning detection in over-water construction from videos](https://doi.org/10.70401/jbde.2026.0039)。[作者论文 PDF](https://oss.sciexplor.com/manuscript/784/publish/JBDE_2025143.pdf) 首页通讯作者为香港理工大学 Yushu Yang，邮件链接为 ys-yushu.yang@connect.polyu.hk。论文报告 ODIV 含 101 个正例片段和 102 个负例片段，数据可联系通讯作者获取。论文的片段数不能当成可用人员事件数。未取得协议或样本。

**中文邮件草稿**

主题　申请 ODIV 数据用于无人机水域救援识别研究

杨老师您好！

我们正在研究以运动时序模型为主、独立视频语义模型交叉验证的水域救援识别方法，希望申请 ODIV 的研究使用权限。能否提供获准使用的原始连续视频、来源分组、时间基准、训练及测试清单、事件起止和负例核实依据？如果已有遇险人员及救援人员的目标框、轨迹编号与可见性标注，也希望了解其覆盖范围。

烦请说明是否允许模型训练、衍生特征保存及独立评估，哪些素材涉及第三方限制，是否需要签署协议。我们计划限制访问权限，仅发布汇总结果，按约定期限删除原片及衍生数据。若仅允许盲测，能否由贵方保管真值并独立评分？

感谢您的时间。

**English draft**

Subject — ODIV research access for aerial water rescue recognition

Dear Yushu Yang,

We are studying motion-based temporal recognition with an independent video branch for water rescue. May we request access to ODIV for research? We would appreciate authorized continuous footage, recording groups, timing metadata, split lists, event intervals and evidence for negative labels. If available, please also indicate the coverage of victim and rescuer boxes, track identifiers and visibility annotations.

Could you clarify permissions for training, storage of derived features and independent evaluation, including third-party restrictions and any required agreement? We propose restricted access, aggregate reporting and deletion of originals and derivatives at the agreed deadline. If evaluation-only access is possible, could your team retain the labels and score frozen predictions independently?

Thank you for considering this request.

## 游泳竞赛与水上动作库补查

- [AHAR](https://github.com/DingdongD/aquatic-activity-dataset) 的挣扎、漂浮和挥手等行为使用毫米波雷达记录，不能直接作为 RGB 轨迹输入。
- [Centrale Lyon 研究页](https://centralelyon.github.io/swimming/)列出两个竞赛数据入口。[SwimTrack](https://github.com/centralelyon/swimtrack) 主分支 README 只有标题。[SportsVideo 固定树](https://github.com/centralelyon/SportsVideo/tree/640df4a21974d5bfccac55ddeb9bfe382252b427) 的路径检索未见 swim，仓库无明确许可。暂未获得可用于训练的游泳原片和身份标注。
- [泳池检测预览](https://github.com/lonlonago/Swimming-Drowning-Detection-Dataset) 为增强静态图像数据说明，未提供可核对的连续人员轨迹。以上条目均不计入正式扩充。

## 2026-12-24 本地数据授权确认与整合记录

- 用户已于 `2026-12-24` 确认本机现有数据均已获得本地处理授权，并提供了 International Drowning Research Alliance (IDRA) 就 Global Drowning Incident Database 的 **GNU LGPL v3.0** 许可确认邮件（发件人 `research@idra.world`，日期 `2026-12-24`）。
- 完整元数据与合规摘要已登记至 [authorization_notice_20261224.json](../outputs/experiments/dual_v3/registry/authorization_notice_20261224.json)。LGPL v3.0 核心义务包括：保留版权/署名/许可声明与文本、修改并分发 LGPL 组件时公开对应源码、以动态链接方式与自有软件结合时遵循 LGPL 合规要求（静态链接或修改库文件需提前评估）。
- **边界**：本次授权解除本地权限挂起，但不放宽去重、保留集零精确重叠、空/冲突框剔除、非水面噪声隔离以及 Tier A/B/C/D 分层隔离；**不自动授权训练、调参、盲测开封或切换默认模型**。

---

## 学术数据申请状态更新 · 2026-12-24（已放弃）

根据用户 2026-12-24 明确指令，上述全部 **4 项需向作者发信申请的学术数据集** 均已**正式放弃**（均未发送邮件）：

1. **Ngo & Perera (MDPI)** — 海岸搜救跟踪研究数据：**已放弃**
2. **Cheng (MDPI)** — 开放水域无人机时序识别数据：**已放弃**
3. **Zell (arXiv:2604.18088)** — 无人机泳者定位真实影像与来源信息：**已放弃**
4. **ODIV** — 水域救援数据集：**已放弃**

记录文件：`outputs/experiments/dual_v3/registry/academic_requests_dropped_20261224.json`（`academic_requests_active: false`）。后续仅使用本机已授权数据与可直接公开下载的数据源。
