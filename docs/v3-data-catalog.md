> **[历史快照 / Historical Snapshot]** 本文反映 2026-12-24 V3 初始清点（当时 `tier_a_verified_frames=0`、`ssl_overlap_with_supervised=0`）；R1–R8 入库后已核出 41/113 监督视频与旧 `train_tcn_ssl_master.jsonl` 存在 SHA-256 重叠，清理后清单位于 `outputs/experiments/dual_v10/phase_d/`。最新状态请参见 [CURRENT_STATUS.md](CURRENT_STATUS.md)。

# V3 本地训练与验证数据全量总目录（2026-12-24）

本目录由 [v3_organize_all_data.py](../scripts/v3_organize_all_data.py) 跨两个仓库（`drone-rescue-rewrite` 与 `drone-rescue-detection`）扫描生成，全程**未复制原片、未解压大包、未启动训练/调参、未开封盲测、未修改默认模型**。所有清单均位于 [dataset_catalog/](../outputs/experiments/dual_v3/registry/dataset_catalog/)，总摘要与文件 SHA-256 见 [catalog_summary.json](../outputs/experiments/dual_v3/registry/dataset_catalog/catalog_summary.json)。

- **授权依据**：[authorization_notice_20261224.json](../outputs/experiments/dual_v3/registry/authorization_notice_20261224.json)（本地处理已授权；`training_authorized: false`，`blind_test_unsealing_authorized: false`）。
- **磁盘剩余空间**：**73.69 GiB**（高于 25 GiB 警戒线；清理废料释放 25.36 GB，解压标准化 5 个压缩包仅占约 2.68 GiB）。

---

## 一、可用验证 / 评估 / 隔离数据集（禁止训练）

### 1. YOLO 冻结验证与保留集（[val_yolo_frozen.jsonl](../outputs/experiments/dual_v3/registry/dataset_catalog/val_yolo_frozen.jsonl)）
合计 **7,403** 条引用、**6,321** 张唯一 SHA-256 图片（与训练清单**精确重叠 = 0**）：

| 角色 | 来源 | 图片数 |
| :--- | :--- | ---: |
| `project_val` | `project_aerial_val` / `project_surface_val` / `canonical_val_local` / `canonical_val_clean` | 162 / 285 / 300 / 285 |
| `project_test` | `canonical_test_local` / `canonical_test_clean` | 219 / 210 |
| `external_eval` | `detection_external_eval` | 131 |
| `upstream_val` | `traindata2_val` / `dst1005_valid` / `skpalu_val` / `ai_drone_valid` | 1,478 / 1,478 / 300 / 164 |
| `upstream_test` | `traindata2_test` / `dst1005_test` / `ai_drone_test` | 1,480 / 747 / 164 |

### 2. 视频诊断回归与跟踪评估（[val_video_diagnostic.jsonl](../outputs/experiments/dual_v3/registry/dataset_catalog/val_video_diagnostic.jsonl)）

| 用途 | 规模 | 约束 |
| :--- | :--- | :--- |
| 历史诊断回归集（23 段） | **23** 段录像 / **19** 个唯一视频 SHA-256 | 禁止训练、禁止用于调参选型 |
| `SeaDronesSee MOT` 跟踪诊断 | **18** 个片段 / **27,259** 帧 | 仅用于跟踪评估（IDF1/IDSW/碎片） |
| **独立盲测集** | **0** 事件 / **0** 来源组 / **0.0** 小时 | 未开封，待独立公开标注源 |

---

## 二、可用训练数据集（零重复、零保留集精确重叠）

### 1. Tier D：YOLO 人员与水面检测

| 存储方式 | 清单文件 | 唯一清洁数 | 明细 |
| :--- | :--- | ---: | :--- |
| **盘面直接可用（含已解压标准化）** | [train_yolo_master.jsonl](../outputs/experiments/dual_v3/registry/dataset_catalog/train_yolo_master.jsonl) | **52,759** 张（**52,218** 张带 YOLO 1 类标签，541 张未标注） | 既有盘面 27,478 张（含 171 条浮标空标签已挂载）+ 解压标准化 5 套压缩包 **25,281** 张（**41,412** 框：`deeprescue` 9,990 / `yolo_drowning` 8,565 / `sard` 3,470 / `swimmer_masks_v2` 2,678 / `hydrovigilance` 578，已剔除 474 冲突框与空掩码） |
| **压缩包索引（待解压）** | [train_yolo_archive_index.jsonl](../outputs/experiments/dual_v3/registry/dataset_catalog/train_yolo_archive_index.jsonl) | **0** 张 | 5 套授权压缩包已全部解压标准化（原 `.zip` 保留） |
| **合计** | — | **52,759** 张 | **已远超 16,000 中间目标**，距 65,403 正式目标差 **12,644** 张 |

> 已隔离至 [quarantine_yolo.jsonl](../outputs/experiments/dual_v3/registry/dataset_catalog/quarantine_yolo.jsonl)：**1,943** 条（保留集精确重叠 + 派生/合成 + 标签错误）。

### 2. Tier C：TCN 自监督实拍连续帧（[train_tcn_ssl_master.jsonl](../outputs/experiments/dual_v3/registry/dataset_catalog/train_tcn_ssl_master.jsonl)）

- **已提取唯一帧**：**61,120** 帧（零重复、零合成、零与 Tier A/B 重叠），距 125,478 目标差 **64,358** 帧（较整理前 **+34,144** 帧 / **2.27 倍**）。
- **来源分布**：既有 `dvids_e23i_ssl` 8,864 + `mobdrone_ssl` 17,472 + `reset_track_ssl` 640 + 新回收 `pretraining/*.pt` 缓存 **34,144** 帧（`dvids_extra` 17,440 / `rescue_next` 6,640 / `dvids_new` 4,896 / `rescue_pool` 2,019 / `rescue_surf` 1,744 / `rescue_surf_medium` 1,405）。
- **均衡性提示**：合并非 MOBDrone 组共 **43,648** 帧 / **138** 组，**通过五折单来源 ≤15% 约束**（最大单组 **14.94%**）；MOBDrone 单一大组（17,472 帧）训练时须单独降采样或分域。

### 3. 本机实拍连续视频总仓（[train_video_raw_inventory.jsonl](../outputs/experiments/dual_v3/registry/dataset_catalog/train_video_raw_inventory.jsonl)）

- 跨 `rewrite/data/external` 与 `dual_v3/acquisition` 去重后，共 **298** 段唯一授权实拍视频（合计 **39.53 GB**；已删除 116 个合成 `swimxyz` 与 11 个重复副本，已排除 20 个回归集命中）。
- 其中 **134** 段已覆盖 SSL 帧，尚有 **164** 段未提取运动 SSL 帧。

### 4. Tier A / B：行为监督与视频语义

| 层级 | 清单文件 | 规模 | 说明 |
| :--- | :--- | :--- | :--- |
| **Tier A（正式可信监督）** | [train_tcn_supervised_master.jsonl](../outputs/experiments/dual_v3/registry/dataset_catalog/train_tcn_supervised_master.jsonl) | **0** 帧（目标 14,400） | 本机仍缺发布方逐人框+角色+时段齐全的无人机/水面连续视频 |
| **Tier B（弱标 / 域受限）** | [train_tcn_supervised_master.jsonl](../outputs/experiments/dual_v3/registry/dataset_catalog/train_tcn_supervised_master.jsonl) | `weak_N06` **5 窗 / 80 帧**；Lifeguard **65 区间**；UDDD 水下 **304 窗** | 不抵扣 Tier A；`weak_N06` 禁 RGB；UDDD 仅水下诊断 |
| **待定角色 / 隔离** | [train_semantic_master.jsonl](../outputs/experiments/dual_v3/registry/dataset_catalog/train_semantic_master.jsonl) | `role_queue` **34 窗 / 544 槽位**；语义待审 **14 窗**（另 23 窗同源重叠隔离） | 目标 1,324 窗 |

---

## 三、完整性校验

`pytest tests/test_v3_dataset_catalog.py tests/test_v3_consolidate_local.py -q`：**10 passed**。
- `yolo_holdout_exact_overlap`: **0**
- `yolo_internal_duplicates`: **0**
- `ssl_internal_duplicates`: **0**
- `ssl_overlap_with_supervised`: **0**
- `tier_a_leakage`: **false**

## 四、已导出可直接训练的单类 YOLO 配置（2026-12-24）

由 [v3_export_yolo_1cls.py](../scripts/v3_export_yolo_1cls.py) 导出至 [yolo_ready_1cls/](../outputs/experiments/dual_v3/preprocessed/yolo_ready_1cls/)（图片采用 NTFS 硬链接零重复，F 盘剩余 **73.06 GiB**）：

- **配置文件**：[dataset.yaml](../outputs/experiments/dual_v3/preprocessed/yolo_ready_1cls/dataset.yaml)（以及分视角 `dataset_aerial_val.yaml`、`dataset_surface_val.yaml`、`dataset_external_val.yaml`）
- **摘要**：[build_summary.json](../outputs/experiments/dual_v3/preprocessed/yolo_ready_1cls/build_summary.json)
- **规模**：`train` **52,218** 张（**106,788** 个 `0: person` 框，含 **1,764** 张空负样本；已从 `SeaDronesSee` 剔除 **15,123** 个非人船只/浮体框）；`val_aerial` **162**、`val_surface` **285**、`val_external` **131**；全分区缺失标签 = **0**，保留集泄漏 = **0**。
