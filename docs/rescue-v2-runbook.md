# 搜救识别实验复现手册

2026 年 12 月 14 日。配套阅读[实验记录](rescue-v2-experiments.md)。以下命令使用 PowerShell 7，依赖同一机器上的原视频、预训练权重和实验缓存。新输出独立保存。只复核本轮结果时执行第一节即可。

## 1　复核已保存的实验

```powershell
Set-Location <path-to-repo>
$py = (Resolve-Path ..\drone-rescue-detection\.venv\Scripts\python.exe).Path
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '3'
$d = 'outputs/experiments/rescue_v2_1212'
$r = 'outputs/experiments/recheck_' + (Get-Date -Format yyyyMMdd_HHmmss)
New-Item -ItemType Directory -Path $r -ErrorAction Stop
$m = 'outputs/joint/maritime-waterborne-rescue-diagnostic.json'
& $py scripts/verify_rescue_trial.py --run $d --out $r/verification.json
& $py scripts/historical_holdouts.py --tracks $d/pool16/sources.json --out $r/history.json
& $py scripts/report_data_quota.py --out $r/quota.json
& $py scripts/assess_graded.py --base $d/median.json --candidate $d/aligned_replay.json --quota $r/quota.json --out $r/assessment.json
& $py scripts/summarize_rescue_trials.py --run $d --quota $r/quota.json --out $r/dashboard
& $py -m pytest -q
```

配额和验收两条命令在本轮均应返回 2，并生成带原因的 JSON。其余命令应返回 0。核验器重算图像索引内的不同摘要数，校验检测清单、监督视频、窗口、编码器、模型及联合回放摘要。图像内容重新核验见第二节。缓存只能证明同一批输入的可追溯性，原始标注是否准确仍需复核。

## 2　采集、隔离、复核

```powershell
& $py scripts/acquire_research.py seadronessee --count 1000
& $py scripts/acquire_research.py buoys --volume 30m --count 200
& $py scripts/acquire_research.py malta --count 3
& $py scripts/audit_dataset_lineage.py --out $r/index
& $py scripts/screen_near_duplicates.py --index $r/index --out $r/screen.json
& $py scripts/prepare_detector_review.py --screen $r/screen.json --out $r/review
& $py scripts/render_image_review.py --queue $r/review/review.jsonl --out $r/review/index.html
```

前三条访问上游，数量为各来源累计请求量，已有旁车记录的文件跳过。只复查已下载资料时跳过前三条。新快照保留原始 URL、摘要和相似配对。游泳者框只用于人员定位。需补齐船上人员等遗漏目标，核验拍摄场次和权利后再导出决定。浮标、浪花背景需排除画面中有未标人员的情况。

已有完整登记表和已审核决定时，以下命令将图片增量写到独立目录。文件名表示待提供的正式材料。正式登记表要覆盖所有既有训练、验证和测试分区，避免同场次不同文件绕过检查。

```powershell
& $py scripts/prepare_detector_review.py --screen $r/screen.json --decisions $r/decisions.jsonl --registry $r/prior.jsonl --out $r/supplement
Get-Content $r/prior.jsonl,$r/supplement/frames.jsonl | Set-Content -Encoding utf8NoBOM $r/registry.jsonl
& $py scripts/report_data_quota.py --frames $r/registry.jsonl --baseline $r/baseline.json --out $r/official_quota.json
```

基数 JSON 的三个键为 detector、supervised、self_supervised，取同一规则核定的历史有效量。正式登记表逐行字段见 src/drone_rescue/data/lineage.py。时序资料在生成最终登记表前加入，保留原片摘要、原帧号、视角、场次、角色、轨迹和有效性。不同任务分开计数。画面重复、窗口重叠和补帧不增加配额。剩余需求按各项 max(0, 3 × 历史有效量 − 已签收总量) 更新。

## 3　复现小样本训练

下列训练沿用隔离后的历史试验输入。检测器串行运行，重新训练可能有浮点差异。每次使用新目录。当前保护程序会用历史来源目录中的分组信息识别跨批次改名的视频。

```powershell
foreach ($size in 'n','s') {
    & $py scripts/train_rescue_detector.py --data $d/index/balanced.yaml --initial "../drone-rescue-detection/weights/pretrained/yolo11$size.pt" --out "$r/yolo11$size" --epochs 5 --size 640 --batch 8 --lr 0.00065 --workers 1 --duty 0.75
    if ($LASTEXITCODE -ne 0) { throw '检测训练失败' }
}
& $py scripts/build_training_index.py --pool-controls --window 16 --out $r/filtered
& $py scripts/index_unlabeled.py --exclude $r/filtered/sources.json --out $r/ssl
& $py scripts/pretrain_motion_tcn.py --data $r/ssl/pretrain.pt --out $r/encoder.pth --device cpu --epochs 18
& $py scripts/compare_rescue_epochs.py --features $r/filtered/features.pt --initial $r/encoder.pth --config $d/filtered16/model.json --out $r/epochs
& $py scripts/filter_motion_windows.py --cache $d/aligned_n.pt --sources $r/filtered/sources.json --out $r/filtered/aligned.pt
& $py scripts/train_paired_motion.py --features $r/filtered/aligned.pt --initial $r/encoder.pth --branch surface --device cpu --out $r/surface.pth
& $py scripts/train_paired_motion.py --features $r/filtered/features.pt --initial $r/encoder.pth --branch aerial --relative --device cpu --out $r/aerial.pth
```

为保留可用内存，复跑示例统一用 1 个加载进程，早期 11n 用了 2 个。轮数对照沿用旧检测器的诊断缓存。最后三条依赖本轮保存的 11n 跟踪窗口和来源白名单，适用于本次整片排除。若调整标注、修改区间或更换检测器，必须从视频重新提取窗口。用已审核的训练轨迹列表替换下列 reviewed_tracks.json，包含 path、sha256、group、label、view、license、reviewed、split 和 anchors。不得直接把自动候选标为已审核。

```powershell
& $py scripts/build_online_motion.py --manifest $m --detector $r/yolo11n/detector/weights/best.pt --temporal $d/filtered16/surface.pth --base $r/filtered/features.pt --reviewed-tracks $r/reviewed_tracks.json --predictions-only --device cpu --batch 1 --out $r/new_tracks.pt
```

用新窗口训练时，把上方水面训练的 features 参数换成 new_tracks.pt。生成另一份配置，分别更新 detector、temporal、aerial_temporal 的 path 和 sha256。不要覆写旧配置，也不要把新权重配给旧的检测缓存。

## 4　回放和验收

```powershell
& $py scripts/run_frozen_cooperation.py --config $d/aligned.json --manifest $m --graded --out $r/aligned.json
& $py scripts/calibrate_graded.py --config $d/aligned.json --report $r/aligned.json --out $r/calibrated
& $py scripts/assess_graded.py --base $d/median.json --candidate $r/aligned.json --quota $r/quota.json --out $r/paired.json
```

上述命令使用已保存的权重，先在 10 段开发集选策略，再在 13 段回归集记录表现。评估须同时报告重复、错人、事件外误报和对应延迟。独立盲测不能使用这批视频或以上校准命令。新盲测清单置于历史清单目录 outputs/joint 之外，包含独立的 val、test 正负场次及逐人目标轨迹。先冻结两份配置和对应登记表，再分别运行 run_frozen_cooperation.py 的 --graded --registry 模式。最后用 assess_graded.py 比较两份同素材报告与候选配额。未通过的权重仅限离线诊断。
