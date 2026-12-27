"""Audit joint experiments. Select by development events only, keep holdout metrics diagnostic."""
import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.assess_graded import compare
from scripts.calibrate_graded import grade, Policy
from scripts.run_frozen_cooperation import file_sha256, load_weights

CANDIDATES = ("on_42/priority", "ensemble/priority", "field_priority", "dual_priority", "dual_field")
CONTROLS = ("on_42/legacy","ensemble/legacy","field_legacy","dual_legacy","field_half",
            "on_123/priority","on_123/legacy","on_2026/priority","on_2026/legacy",
            "new_primary","legacy_primary","new_controls","legacy_controls")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rank(dev):
    y, r = dev["yellow"], dev["red"]
    return (r["false_per_minute"] <= 1, y["hits"], r["hits"], -r["false_alerts"],
            -y["false_alerts"], -r.get("duplicate",0), -y.get("duplicate",0), -(r["median_delay"] or 0),
            -(y["median_delay"] or 0))


def longer(dev, original):
    if not dev or any(r["split"] != "val" for r in dev):
        raise ValueError("only development videos allowed")
    policies = [replace(original, confirm=c, credit=k, fast=min(k, 6))
                for c in (.75, .8, .85, .9, .92, .96) if c > original.suspect
                for k in (5, 7, 10, 12)]
    return max(policies, key=lambda p: rank(grade(dev,p))), len(policies)


EXTRA = ("sustained","raised","persistent","combined")


def extend(folder, mode):
    source = "sustained" if mode == "combined" else "calibrated"
    cfg = read(folder / (source+".json"))
    result = read(folder / (source+"_result.json"))
    if file_sha256(folder / (source+".json")) != result["config_sha256"]:
        raise ValueError("calibration checksum mismatch")
    traces = result["traces"]
    original = Policy(**cfg["graded"])
    if mode == "sustained":
        policy, n = longer(traces["val"], original)
    else:
        dev = traces["val"]
        if not dev or any(row["split"] != "val" for row in dev):
            raise ValueError("only development videos allowed")
        votes = (3,) if mode == "raised" else (4,5)
        choices = [replace(original, raised_confirm=.65, raised_votes=k) for k in votes]
        policy, n = max(choices,key=lambda p:rank(grade(dev,p))), len(choices)
    result["metrics"] = {k:grade(rows,policy) for k,rows in traces.items()}
    result["policy"] = cfg["graded"] = asdict(policy)
    result["validation_trials"] += n
    path = folder / (mode+".json")
    path.write_text(json.dumps(cfg,indent=2))
    result["config_sha256"] = file_sha256(path)
    (folder / (mode+"_result.json")).write_text(json.dumps(result,allow_nan=False))


def inventory(v,quota):
    import torch
    x = torch.load(v / "online.pt",map_location="cpu",weights_only=True)
    added = sum(read(v / "online.json")["added"].values())
    pairs = list(zip(x["source_sha256"],x["frame_ids"],strict=True))
    def unique(rows):
        return {(source,int(i)) for source,frames in rows for i in frames}
    manual, predicted = unique(pairs[:-added]), unique(pairs[-added:])
    rows = list(map(json.loads,(v / "drills/frames.jsonl").read_text().splitlines()))
    real = {(r["source_sha256"],r["frame"]) for r in rows if r["role"] in ("drill","control")}
    if manual != {(r["source_sha256"],r["frame"]) for r in rows}:
        raise ValueError("manual frame inventory mismatch")
    q = quota["quarantined_inventory"]
    counts = dict(candidate_frames=(21794,read(v/"expanded/summary.json")["candidate_total"]),
                  trained_images=(3794,len(set((v/"detection/train.txt").read_text().splitlines()))),
                  supervised_with_proxy=(1009,len(manual)), supervised_without_proxy=(590,len(real)),
                  ssl_train=(17668,read(v/"ssl/summary.json")["unique"]["train"]),
                  predicted_windows=(35,added),predicted_frames=(108,len(predicted)),
                  quarantined_images=(1200,q["seadronessee"]+q["buoys"]),
                  quarantined_videos=(3,q["malta"]+q["dvids"]))
    return dict(counts={k:dict(previous=a,current=b,factor=round(b/a,4),doubled=b>=2*a)
                        for k,(a,b) in counts.items()}, union_frames=len(manual | predicted),
                extra_prediction_frames=len(predicted-manual), quota=quota)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=ROOT/"outputs/experiments/joint_1214")
    parser.add_argument("--previous",type=Path,default=ROOT/"outputs/experiments/rescue_v2_1212")
    args = parser.parse_args()
    v = args.run
    records, choices = [], []
    for name in CANDIDATES + CONTROLS:
        folder = v / name
        eligible = name in CANDIDATES
        if eligible:
            for mode in EXTRA:
                extend(folder, mode)
        for variant in ("fixed","calibrated") + (EXTRA if eligible else ()):
            path = folder / (variant+".json")
            result = read(folder / (variant+"_result.json"))
            cfg = read(path)
            if file_sha256(path) != result["config_sha256"] or Policy(**result["policy"]) != Policy(**cfg["graded"]):
                raise ValueError(f"inconsistent config {path}")
            if eligible:
                if not cfg["cooperative"] or cfg["temporal_weight"] != .85:
                    raise ValueError("joint TCN priority required")
                choices.append((rank(result["metrics"]["val"]),path))
            for split,levels in result["metrics"].items():
                for level,m in levels.items():
                    records.append(dict(model=name,policy=variant,eligible=eligible,split=split,level=level,
                                        **{k:m.get(k,0) for k in ("events","hits","false_alerts","duplicate",
                                           "wrong_target","false_per_minute","median_delay","background_seconds")}))
    with (v/"metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    score,path = max(choices,key=lambda c:c[0])
    load_weights(read(path))
    result = read(path.with_name(path.stem+"_result.json"))
    quota = read(v/"quota.json")
    report = dict(diagnostic_only=True, selected=path.relative_to(v).as_posix(),
                  sha256=file_sha256(path), validation_rank=score,metrics=result["metrics"],
                  data=inventory(v,quota), comparisons={})
    for name in ("median","aligned_replay","graded"):
        report["comparisons"][name]=compare(read(args.previous/(name+".json")),result,quota)
    (v/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    (v/"research_candidate.json").write_bytes(path.read_bytes())
    if (v/"check_direct.json").exists():
        direct = read(v/"check_direct.json")
        if direct["config_sha256"] == report["sha256"]:
            checks = []
            for split, rows in direct["video_traces"].items():
                for row in rows:
                    old = next(r for r in result["traces"][split]
                               if all(r[k]==row[k] for k in ("video_sha256","start_frame","frame_count")))
                    pairs = list(zip(row["evidence"],old["evidence"],strict=True))
                    if any((a["frame"],a["track"])!=(b["frame"],b["track"]) for a,b in pairs):
                        raise ValueError("different direct observations")
                    error = max((abs(a["risk"]-b["risk"]) for a,b in pairs), default=0.)
                    equal = row["graded"]["events"] == old["graded"]["events"]
                    if not equal or error>1e-4:
                        raise ValueError("direct replay mismatch")
                    checks.append(dict(group=row["group"],n=len(pairs),events_equal=equal,max_diff=error))
            (v/"parity.json").write_text(json.dumps(dict(sha256=report["sha256"],checks=checks),indent=2))
    print(report["selected"],score)


if __name__ == "__main__":
    main()

