"""Run the frozen cooperative candidate, without fitting on the supplied videos."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.historical_holdouts import identity, protection
from drone_rescue.evaluation.video_alerts import AlertSettings, evaluate_videos, replay_alerts, flag_overlapping_alerts
from drone_rescue.inference.joint import JointScorer
from scripts.run_joint_video import read_manifest, file_sha256


def load_weights(cfg):
    weights = {}
    roles = ["temporal","detector","aerial_temporal","pose_weights","review_weights"]
    if "vessel_weights" in cfg:
        roles.append("vessel_weights")
    if "secondary_detector" in cfg:
        roles.append("secondary_detector")
        if cfg["secondary_detector"]["sha256"] in (cfg["detector"]["sha256"],cfg["review_weights"]["sha256"]):
            raise ValueError("duplicate detector weights")
    for name in roles:
        path = ROOT / cfg[name]["path"]
        if file_sha256(path) != cfg[name]["sha256"]:
            raise ValueError(f"{name} checksum mismatch")
        weights[name] = path
    return weights


def check_training_history(registry, blocked):
    groups = set(blocked['group'])
    digests = set(blocked['hash'])
    with registry.open(encoding='utf-8-sig') as records:
        for line in records:
            if not line.strip():
                continue
            row = json.loads(line)
            if row['split'] != 'train':
                continue
            if (identity(row['group']) in groups or row['source_sha256'].lower() in digests
                    or (row.get('parent_sha256') or '').lower() in digests):
                raise ValueError('historical evaluation source in training registry')


def resolve_review_scale(arg_value, cfg, has_registry):
    review_scale = cfg.get('review_scale') if arg_value is None else arg_value
    if has_registry and review_scale != cfg.get('review_scale'):
        raise ValueError('local review setting differs from frozen configuration')
    return review_scale


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/cooperative_replay.json")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument('--registry',type=Path,help='frozen signed-off frame register for independent evaluation')
    p.add_argument('--save-windows',type=Path,help='diagnostic motion replay for a single frozen detector')
    p.add_argument("--graded", action="store_true", help="record yellow and red decisions alongside legacy results")
    p.add_argument("--review-scale",type=int,choices=(2,3),help="extra local person review")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--manifest", type=Path)
    args = p.parse_args()
    if args.save_windows and (args.registry or args.video or not args.graded):
        p.error('motion caching is restricted to graded diagnostic manifests')
    if args.registry and (not args.manifest or not args.graded):
        p.error('registry requires a graded evaluation manifest')
    cfg = json.loads(args.config.read_text())
    try:
        review_scale = resolve_review_scale(args.review_scale, cfg, bool(args.registry))
    except ValueError as exc:
        p.error(str(exc))
    paths = load_weights(cfg)
    params = {k: cfg[k] for k in ("confidence", "tracking_confidence", "cooperative",
                                  "approach_gate", "imgsz", "tiled", "tile_grid")}
    model = JointScorer(paths["detector"], paths["temporal"], device=args.device, review_scale=review_scale,
                        temporal_weight=cfg.get("temporal_weight"), secondary_weights=paths.get("secondary_detector"),
                        vessel_weights=paths.get("vessel_weights"), vessel_overlap=cfg.get("vessel_overlap", 0.45),
                        **params, aerial_weights=paths["aerial_temporal"], pose_weights=paths["pose_weights"],
                        review_weights=paths["review_weights"], require_head=cfg.get("require_head", False))
    if args.save_windows:
        import torch
        args.save_windows.mkdir(exist_ok=False, parents=True)
        recorded = []
        def capture(module, inputs):
            recorded.extend(zip(*(t.detach().cpu().clone() for t in inputs), strict=True))
        model.temporal.register_forward_pre_hook(capture)
    settings = AlertSettings(threshold=cfg["threshold"], min_credit=cfg["min_credit"], cooldown=cfg["cooldown"])
    run = dict(sample_hz=cfg["sample_hz"], max_age=cfg["max_age"], batch_size=cfg["batch_size"], include_boxes=True)
    result = dict(config_sha256=file_sha256(args.config), threshold=settings.threshold,
                  min_credit=settings.min_credit, cooldown=settings.cooldown, frozen=True)
    if args.video:
        trace = model.score_video(args.video, **run)
        result.update(trace, video=str(args.video), video_sha256=file_sha256(args.video),
                      alerts=flag_overlapping_alerts(trace, replay_alerts(trace, settings), settings.cooldown))
    else:
        rows = read_manifest(args.manifest,graded=args.graded)
        groups = {identity(r["group"]) for r in rows}
        if not model.training_groups or groups.intersection(map(identity, model.training_groups)):
            raise ValueError("TCN training source overlap or missing provenance")
        seen = bool(groups.intersection(map(identity, cfg["seen_groups"])) or
                    {v.lower() for v in cfg["seen_digests"]}.intersection(r["video_sha256"] for r in rows))
        result.update(manifest_sha256=file_sha256(args.manifest), reused_source=seen)
        if args.registry:
            from drone_rescue.data.lineage import verify_run
            # A new blinded manifest lives outside the historical diagnostic folder.
            archive = protection(ROOT / 'outputs/joint', [dict(group=r['group'], path=r['video'],
                                 sha256=r['video_sha256']) for r in rows])
            if archive['missing']:
                raise ValueError('incomplete historical holdout inventory')
            if seen or archive['excluded']:
                raise ValueError('previously viewed recording in independent evaluation')
            check_training_history(args.registry, archive['blocked'])
            registry_hash=verify_run(cfg,args.registry,rows,paths,result['manifest_sha256'])
            result.update(lineage_verified=True,registry_sha256=registry_hash,baseline=cfg['lineage']['baseline'])
        traces = {"val": [], "test": []}
        for number, row in enumerate(rows):
            trace = model.score_video(row["video"], start_frame=row.get("start_frame", 0),
                                      end_frame=row.get("end_frame"), **run)
            if args.save_windows:
                if len(recorded) != len(trace['evidence']):
                    raise ValueError('misaligned recorded observations')
                cache = dict(config=result['config_sha256'],video=row['video_sha256'],
                             manifest=result['manifest_sha256'],start=row.get('start_frame',0),
                             keys=[(r['frame'],r['track']) for r in trace['evidence']])
                if recorded:
                    features, masks = zip(*recorded)
                    cache.update(features=torch.stack(features),mask=torch.stack(masks))
                torch.save(cache,args.save_windows/f'{number:03}.pt')
                recorded.clear()
                print(number, row['group'], len(cache['keys']), flush=True)
            trace["alerts"] = flag_overlapping_alerts(trace, replay_alerts(trace, settings), settings.cooldown)
            traces[row["split"]].append({**trace, **row, "video": str(row["video"])})
        result["video_traces"] = traces
        for split, entries in traces.items():
            concurrent=any(b[0]<a[1] for r in entries for a,b in zip(r['events'],r['events'][1:]))
            result[split] = ({'legacy_unavailable':'simultaneous targets'} if concurrent
                             else evaluate_videos(entries, settings))
    result["review_scale"] = review_scale
    if args.graded:
        from drone_rescue.evaluation.graded import Policy, measure, transitions
        from dataclasses import asdict
        policy = Policy(**cfg.get("graded",dict(confirm=settings.threshold,credit=settings.min_credit,
                                                 cooldown=settings.cooldown)))
        result["policy"] = asdict(policy)
        def grade(row):
            row["graded"] = transitions(row["evidence"],row["fps"],row["frame_count"],policy)
        if args.video:
            grade(result)
        else:
            for split,items in traces.items():
                for row in items:
                    grade(row)
                result[split]["graded"] = {level: measure(items,level) for level in ("yellow","red")}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(args.out)


if __name__ == "__main__":
    main()
