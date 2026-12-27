# 公开游泳/溺水视频与图像资料全量调研（2026-12-24）

> 调研范围：公有领域（CC0/美国政府作品）、私有作者但采用开源许可（CC BY / Apache / MIT 等）、以及 B 站（哔哩哔哩）可找到的相关视频。
> 许可字段均经 API 或页面核实（标注"待核"的除外）。本目录与 [v3-sources.md](v3-sources.md)、[v3-data-catalog.md](v3-data-catalog.md) 互补：后两者记录"已入库"，本文件记录"全网可获取来源"。

---

## 一、公有领域（可无限制使用）

| 名称 | 内容 | 许可 | 链接 | 备注 |
|---|---|---|---|---|
| **SeaDronesSee** | 无人机海上人员/船只检测，约 20K 图 + MOT 序列，类别 swimmer/boat/jetski/救生设备/浮标 | **CC0 1.0**（数据）+ MIT（代码），HF 镜像 API 已核实 cc0-1.0 | https://github.com/Ben93kie/SeaDronesSee · https://huggingface.co/datasets/dronefreak/SeaDronesSee · https://macvi.org/ | 本项目已用；**注意 CC0 是官方发布许可，ObjEarth 的 MOT 镜像页提示 CC BY-NC 4.0，两来源许可冲突，MOT 分区维持隔离** |
| **DVIDS（美国国防部影像库）** | 海岸警卫队救生员训练、急流救援、水中生存测试等高清实拍视频/照片 | **公有领域**（美国政府作品） | https://www.dvidshub.net/ 搜索 `rescue swimmer`、`water survival`、`swift water rescue`、`drowning` | 本项目已入库 298 段中大量来源；无逐人标注，作 SSL/背景用 |
| **NOAA Photo & Video Library** | 海上搜救、落水回收 B-roll | **公有领域** | https://photolib.noaa.gov/ | 少量人员镜头 |
| **Wikimedia Commons 泳姿视频** | 户外/室内游泳、冲浪等 CC 视频 | CC BY / CC BY-SA / GFDL（逐文件核实） | https://commons.wikimedia.org/wiki/Category:Videos_of_humans_swimming_outdoor · https://commons.wikimedia.org/wiki/Category:Videos_of_people_swimming_indoor · https://commons.wikimedia.org/wiki/Category:Videos_of_surfing | 脚本 `scripts/v3_sources.py discover` 已接 36 条；扩展类别可用 `Category:Swimming` 树 |
| **Pexels / Pixabay / Coverr 泳装·泳池·救生员素材** | 水面/泳池/救生塔实拍短视频 | Pexels License / Pixabay Content License（免费商用、无须署名、不可原样再分发） | https://www.pexels.com/search/videos/swimming/ · https://pixabay.com/videos/search/lifeguard/ | 无溺水行为类别，仅泳姿/场景负样本与背景 |
| **Prelinger / Internet Archive 政府安全教育片** | 老式水安全/救生员教学片（如 ABCs of Water Safety） | 逐件核实，多为公有领域或未知版权 | https://archive.org/search?query=drowning%20AND%20mediatype%3A(movies) | 画质差，仅背景参考；商用前逐件查 rights 字段 |

## 二、私有作者 · 开源许可（学术发布）

| 名称 | 内容 | 许可（核实状态） | 链接 | 备注 |
|---|---|---|---|---|
| **MOBDrone** | 无人机"人员落水"检测视频基准，17h/110K 帧 | **CC BY 4.0**（Zenodo API 已核实） | https://zenodo.org/records/5996890 · 评测代码 https://github.com/ciampluca/MOBDrone_eval | 本项目已有原片 |
| **SWIM2（马耳他）** | 各泳姿完整比赛视频（自由泳/仰泳/蛙泳/蝶泳、转身、出发、终点），68.9 GB | **CC BY 4.0**（Zenodo API 已核实） | 第一卷 https://zenodo.org/records/19882319 · 第二卷 https://zenodo.org/records/19912136 · TURN https://zenodo.org/records/19450891 · FINISH https://zenodo.org/records/16881033 · STARTS https://zenodo.org/records/19438588 | 本项目已抽样；视角 Above/Under 需逐段甄别（v3 已有审计） |
| **SwimXYZ（合成）** | 百万帧合成游泳视频 + 2D/3D 关节/SMPL 真值，含 aerial 视角 | **CC BY 4.0**（Zenodo API 已核实） | 项目页 https://g-fiche.github.io/research-pages/swimxyz/ · arXiv:2310.04360 · Zenodo 系列记录（如 Backstroke Part 2 https://doi.org/10.5281/zenodo.8401680） | 合成域，只能作预训练/蒸馏，不能进真实评估 |
| **UM-SWIM-360（马耳他大学 DIVE 项目）** | 真实游泳 CV 数据集（动/静态，头部检测与面部模糊） | **Apache-2.0**（HF API 已核实） | https://huggingface.co/datasets/UM-SWIM-360/swim-360-dynamic-cv-dataset · https://huggingface.co/datasets/UM-SWIM-360/swim360-static-cv-dataset | 运动员影像，含匿名化处理；注意数据伦理条款 |
| **Buoys（浮标检测）** | 无人机浮标图像 30/50/70m 三距离 | **CC BY 4.0**（已核实） | https://zenodo.org/records/7755621 | 本项目 rescue_v2_candidates 已用 |
| **RipAID** | 离岸流（rip current）标注图像，海滩安全 | **CC BY 4.0**（Zenodo API 已核实，2026-01） | https://zenodo.org/records/18196300 | 离岸流=溺水高发前兆场景，可作海域上下文负样本 |
| **SDVDs（声呐溺水受害者）** | 河底模拟人声呐图 + 分割掩码 | Zenodo 公开记录（版本 2.0，2024-11） | https://zenodo.org/ 搜索 `SDVDs sonar drowned victim` | 非光学域，仅多模态参考 |
| **binglunwang/SWIM-videos（HF）** | 合成游泳动作视频（top/side 视角 MP4） | **CC BY 4.0**（HF API 已核实） | https://huggingface.co/datasets/binglunwang/SWIM-videos | 合成 |
| **electricsheepafrica/…-drowning-water-safety-all（HF）** | 水安全合成图像+表格 | **CC BY 4.0**（HF API 已核实） | https://huggingface.co/datasets/electricsheepafrica/africa-synth-drowning-water-safety-all | 合成，规模小 |
| **DUT Swimmers** | 爱琴海大学 UAV 开放水域泳者检测照片+框 | 论文要求引用，许可页未明示（待核） | https://robotics.pme.duth.gr/ · 论文 doi:10.3390/s19163542 | 小而经典，适合交叉验证 |
| **ComplexSea** | 海面复杂背景人员检测（近岸实拍） | Mendeley Data 页面标注（通常 CC BY 4.0，待复核条目页） | https://data.mendeley.com/datasets/28zjh6bmjv/1 | 本项目已抽样 128 对；分段下载曾 403 |
| **MassMIND** | 海事长波红外（LWIR）分割数据，夜间/眩光海面 | GitHub 标 NOASSERTION（论文声明公开，**商用前必查**） | https://github.com/uml-marine-robotics/MassMIND | 热成像补模态 |
| **MarOtiC** | 海岸人员落水检测（RGB+热成像） | 数据可用性声明待核 | 论文 "MarOtiC: A large-scale annotated RGB and thermal dataset for VLM detection of Man-Overboard"（2023）→ 依 DOI 找作者发布渠道 | 检索未命中独立下载站，需联系作者 |

## 三、社区平台数据集（页面自标许可，入库前逐包审计）

### Kaggle（本项目已有获取管线 `scripts/run_v3.py acquire --provider kaggle`）

| 数据集 | 规模/内容 | 页面标称许可 | 链接 |
|---|---|---|---|
| Deep Rescue（已入库） | 9,990 训练图，10,603 遇险框 | 平台标 CC0（归档标 Unknown→已隔离待核） | https://www.kaggle.com/datasets/deeprescue/drowning-dataset |
| YOLO drowning（已入库） | 8,565 图，泳池 2,009 遇险框 | 平台标 MIT | https://www.kaggle.com/datasets/nvbangg/yolo-drowning-dataset |
| SARD（已入库） | 4,041 图 5,229 人框，SAR 切片 | 未明示（待核） | https://www.kaggle.com/datasets/nikolasgegenava/sard-search-and-rescue |
| HydroVigilance（已入库） | 627 图 UAV 洪水视觉，标签顺序冲突 | 未明示 | https://www.kaggle.com/datasets/usman34/hydrovigilance-uav-flood-vision-dataset |
| Swimming and Drowning DataSet | 分类图（Alanoud Awaji） | 未明示 | https://www.kaggle.com/datasets/alanoudawaji/swimming-and-drowning-dataset |
| AFO 航拍漂浮物（已抽样） | 千级 UAV 人/漂浮物框 | 镜像 **CC BY-NC-SA 3.0**（HF API 已核实→非商用！） | https://www.kaggle.com/datasets/jangsienicajzkowy/afo-aerial-dataset-of-floating-objects · https://huggingface.co/datasets/jgasienica/afo-dataset |
| SeaDronesSee-MOT sampled | SeaDronesSee MOT 采样版 | 上游许可继承（CC0 存疑，待核） | https://www.kaggle.com/datasets/rameezakther/seadronessee-mot-sampled-dataset |
| thermal mannequin fall | 热成像假人落水 2,900 图 | 未明示 | https://www.kaggle.com/datasets/ivannikolov/thermal-mannequin-fall-image-dataset |
| dead-drowning-people | 死亡溺水者图像（法医用，非检测素材） | 未明示 | https://www.kaggle.com/datasets/mohamedaradwan/dead-drowning-people-dataset | ⚠️ 内容敏感，不适合检测训练 |
| swimmer ripcurrent augmentation | 泳者+离岸流 YOLO11 增强包 | 未明示 | https://www.kaggle.com/datasets/mostafasobeih/swimmerripcurrentaugmentationyolo11 |

> Kaggle 公开 API 检索词（可复跑）：`drowning / swimmer / lifeguard / water rescue / man overboard`，端点 `https://www.kaggle.com/api/v1/datasets/list?search=...`。

### Roboflow Universe（多为 **CC BY 4.0**，一键导出 YOLO/COCO/VOC）

- 搜索入口：https://universe.roboflow.com/search?q=drowning
- https://universe.roboflow.com/drowning-7hhhv/drowning-detection-6dyd9 （drowning/swimming 多类）
- https://universe.roboflow.com/drowning-twnmm/swimming-and-drowning-detection （数千图，swimming/struggling/drowning）
- 其它常见包：`osama-heikal` 溺水集、普庆大学 `drowning_final`、各 `swimming-pool-person` 包。
- 导出前逐项目确认 license 徽标；Roboflow 默认 CC BY 4.0 但上传者可选私有。

### Hugging Face（除上表外）

- `sushicoral/drowning`、`ybli/yolo-swimming-sport-detection` —— 许可未标注（**未标许可 = 默认无授权，仅调研**）。
- 模型/演示：https://huggingface.co/triq0/lifeguard-drone-ddt（航拍泳池 YOLO 权重）、https://huggingface.co/spaces/danhle152/ssd300-drowning-demo。
- 检索端点：`https://huggingface.co/api/datasets?search=drowning|swim|overboard|lifeguard`。

### Figshare / DataCite

- **UDDD 水下溺水检测**（5,613 张 640×640，Swimming/Struggling/Drowning 三类均衡，YOLO txt；本项目已取训练图）：DOI https://doi.org/10.6084/m9.figshare.29497235.v2 · 许可见 https://api.datacite.org/dois/10.6084/m9.figshare.29497235.v2
- Figshare 检索：https://figshare.com/search?q=drowning%20detection（多数 CC BY 4.0，逐条目确认）。

### GitHub 开源仓库（代码许可 ≠ 数据许可，注意区分）

| 仓库 | 许可 | 数据情况 |
|---|---|---|
| https://github.com/Z5cc/drowning-detection | 代码未标（依赖 MIT） | 自称发布"新公开溺水视频数据集"（YOWOv2+ConvLSTM 时空定位），视频权属未核实 |
| https://github.com/JianJiaXian/DrownAI | **Apache-2.0** | 含 data_test 样例视频 + 作者 Google Drive 补充训练视频（链接在 README） |
| https://github.com/esonhjz/H20Saver | **MIT** | 配套 HF 权重 EsonH/best.pt；数据集分发方式待查 |
| https://github.com/randhana/Drowning-Detection- | MIT | 样例检测视频 |
| https://github.com/Hasibwajid/Automated-Drowning-Detection-YOLOV8 | 未标 | 引用 Roboflow 池内数据 |
| https://github.com/Nico31415/Drowning-Detector | 未标（173★） | HKU SAIL 项目，视频演示逻辑 |
| https://github.com/SKPalu/drowning-detection-dataset | 未标 | 自制溺水检测数据集（本项目 val 含 skpalu_*） |
| https://github.com/yashpotdar-py/drowning-detection-system | MIT | 数据经 Roboflow API 拉取 |
| https://github.com/winter2897/Search-and-Rescue-SAR-at-sea-with-UAV | 未标 | 仿真生成 SAR 航拍训练数据 |

## 四、B 站（哔哩哔哩）可用线索

**许可红线**：B 站默认版权策略为"未经作者授权，禁止转载"，**不构成任何开源许可**。经逐条核查，本次检索命中的视频均未见 CC 协议标识——因此下表只能作为①选题/行为定义参考、②联系 UP 主取得书面授权的对象、③UP 主简介里附带的第三方链接线索。**不得直接抓取入库训练。**

| 主题 | 标题 | UP 主 | 链接 | 价值 |
|---|---|---|---|---|
| 数据集介绍 | [数据集][目标检测]游泳者溺水数据集VOC+YOLO 895张（swimmer 1433框/drowning 97框） | 未来自主研究中心 | https://www.bilibili.com/video/BV1qy421q7of/ | 行为类别定义参考；获取需联系 UP |
| 数据集介绍 | 基于YOLOv8无人机海上目标检测（SeaDroneSee v2，6类）演示 | 目标检测数据集合 | https://www.bilibili.com/video/BV1Rm8szHEJt/ | 印证 SeaDronesSee 用法；UP 渠道为有偿（勿采用） |
| AI 系统演示 | AI算法与图像处理：溺水识别（港大 SAIL） | AI算法与图像处理 | https://www.bilibili.com/video/BV17v411k7Ka/ | 简介附 https://github.com/Nico31415/Drowning-Detector |
| 真实记录 | 溺水实拍 1/2/3（搬运自快手/抖音，无"禁止转载"标识≠CC） | 昔日重来19970920 | https://www.bilibili.com/video/BV1bPCGz3ELg/ · BV1rnCGzbE5Z · BV1rJCGzFEMq | 真实溺水行为样本线索；版权链条不清，仅可顺藤摸原发布方 |
| 水下实拍 | 真实溺水呛水 BO 水下记录（附原 YouTube 链接 youtu.be/6c5uFlUKa_M） | Miside真人版试炼 | https://www.bilibili.com/video/BV1ba411L7e8/ · https://www.bilibili.com/video/BV1qabAzFEmW/ | 被动溺水/救援瞬间；同样需原作者授权 |
| 安全教育 | 防溺水微电影/央视警示片/警察网拍摄花絮 | 相对论科技 / 平安家園 / 中国警察网 | https://www.bilibili.com/video/BV1C14y1U7Qk/ · BV13m8CzNEnt · BV1BwKk6YEtM | 模拟溺水姿态片段（官方媒体转载需另行授权） |
| 泳姿/自救负样本 | 梦觉教游泳《游泳的自救与救生》8 期合集、踩水教学 | 梦觉教游泳 / 康康游泳技术 / 西安游泳先生 | https://www.bilibili.com/video/BV1zR4y1J7DU/ · BV11s41137y7 · BV1snkyzdEkw | 正常踩水/漂浮 vs 挣扎的时序对照素材线索 |
| 救生员训练 | 游泳救生员培训考核纪实 | 加贝体育 / 咖啡猫带你学游泳 | https://www.bilibili.com/video/BV1rsCUzaEaf/ · BV1ASC9zDEao | 救生动作时序参考 |

> B 站检索入口（可复跑）：`https://search.bilibili.com/all?keyword=<词>`；词表：溺水模拟 / 防溺水演示 / 游泳者溺水数据集 / 溺水检测YOLO / 无人机溺水检测 / 救生员训练 / 踩水自救。若未来出现标注"CC BY-NC-SA"等创作共享声明的稿件，逐条截图存证后方可入库。

## 五、行为/时序补充（非溺水专属，但含水上动作）

- **Diving48**（跳水动作视频，OpenDataLab 镜像）：https://opendatalab.com/OpenDataLab/Diving48 —— 入水/起跳时序。
- **Kinetics-700** 含 `swimming, breaststroke/backstroke/…` 类：下载入口 https://github.com/cvdfoundation/kinetics-dataset （视频源自 YouTube，许可继承风险同 B 站）。
- **SportsPose / AthletePose3D**：游泳姿态相关 3D 关键点基准（GitHub 检索）。
- **DUO 水下目标检测**：https://opendatalab.com/OpenDataLab/DUO —— 水下视觉域适应。

## 六、结论与优先级建议

1. **即刻可加大用量（许可干净 + 视频形态）**：DVIDS（公有领域实拍，继续扩 rescuer/swimmer 训练类目）、SWIM2 + Commons 泳姿（CC BY，泳姿时序负样本）、SeaDronesSee train 分区（CC0，已核实官方仓库许可；MOT 镜像除外）、MOBDrone（CC BY，已有）。
2. **图像补强（CC BY 4.0）**：Buoys、RipAID、UM-SWIM-360（Apache-2.0）。
3. **需逐包许可审计才能扩用**：Kaggle 溺水包（Deep Rescue 的 CC0/Unknown 冲突、nvbangg MIT 待归档内复核）、Roboflow 社区集、Figshare UDDD、ComplexSea、MassMIND。
4. **仅研究用（NC/ND）**：AFO（CC BY-NC-SA 3.0）、SeaDronesSee MOT 镜像（CC BY-NC 4.0 提示）。
5. **只作线索、不得直接入库**：全部 B 站视频、Kinetics/YouTube 系、付费渠道（lonlonago 89 美元 Stripe 包、"目标检测数据集合"公众号包等——付费≠授权再分发）。
6. **申请路线**：MarOtiC、DrownEval/SDI50 类论文自建集走 [v3-sources.md](v3-sources.md) 的邮件申请模板；Z5cc 新视频集可直接开 GitHub Issue 索要发布渠道与许可文本。

*检索方法留档：Zenodo API `GET /api/records?q=...&type=dataset`；Figshare API `POST /v2/articles/search`；Kaggle API `/api/v1/datasets/list?search=`；HF API `/api/datasets?search=`（本轮全部实跑核实）；GitHub Search API topic:drowning-detection。*
