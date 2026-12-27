"""Read-only audit of the joint_1216 local artifacts. Run from rewrite root."""
from pathlib import Path
import sys, json, hashlib
from collections import Counter
import torch
import numpy as np

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "src")]
from scripts.train_video_clip_head import evaluate_scale_oof, assign_group_folds, load_blocked_groups, identity
from scripts.assess_graded import compare, event_diagnostics
from scripts.calibrate_graded import grade, Policy

torch.set_num_threads(2)
v = Path("outputs/experiments/joint_1216")

def read(name):
    return json.loads((v/name).read_text(encoding="utf-8-sig"))

def sha(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def audit():
    report = {}
    cfg = read("calibrated_video/policy.json")
    r = read("calibrated_video/replay.json")
    raw = read("diag_graded_video.json")
    assert sha(v/"calibrated_video/policy.json")==r["config_sha256"]
    assert sha(v/"diag_graded_video.json")==r["source_report_sha256"]
    assert sha(v/"cooperative_v1216_video.json")==raw["config_sha256"]
    assert sha("outputs/joint/maritime-waterborne-rescue-diagnostic.json")==raw["manifest_sha256"]
    for name,c in [("candidate",cfg),("default",read(Path("configs/cooperative_replay.json").resolve()))]:
        report[name]={k:sha(t["path"])==t["sha256"] for k,t in c.items() if isinstance(t,dict) and "sha256" in t}
    report["metrics"]={}
    for split, rows in raw["video_traces"].items():
        metrics=grade(rows,Policy(**cfg["graded"]))
        assert json.loads(json.dumps(metrics))==r["metrics"][split]
        report["metrics"][split]=metrics
    report["events"]=[j for rows in raw["video_traces"].values() for row in rows
                      for j in event_diagnostics(row,cfg["graded"])]
    direct=read("parity_direct.json")
    assert direct["config_sha256"]==r["config_sha256"]
    report["parity"]=[]
    for split,rows in direct["video_traces"].items():
        for row in rows:
            ref=next(o for o in raw["video_traces"][split] if all(o[k]==row[k] for k in ("video_sha256","start_frame","frame_count")))
            pairs=list(zip(row["evidence"],ref["evidence"],strict=True))
            assert all((a["frame"],a["track"])==(b["frame"],b["track"]) for a,b in pairs)
            report["parity"].append([len(pairs),max((abs(a["risk"]-b["risk"]) for a,b in pairs),default=0),
                                     row["graded"]["events"]==ref["graded"]["events"]])
    report["assessment"]=compare(read("../rescue_v2_1212/median.json"),r,read("../joint_1214/quota.json"))
    tcn=read("diag_calibrated/replay.json")
    assert sha(v/"diag_calibrated/policy.json")==tcn["config_sha256"]
    report["tcn_metrics"]={k:grade(rows,Policy(**tcn["policy"])) for k,rows in tcn["traces"].items()}
    assert json.loads(json.dumps(report["tcn_metrics"]))==tcn["metrics"]
    images={}
    for name in ("v8_dual_train","surface_val","aerial_val"):
        paths=(v/"detection_v8"/(name+".txt")).read_text().splitlines()
        images[name]=[sha(p) for p in paths]
        if name=="v8_dual_train":
            dup={h:[] for h,n in Counter(images[name]).items() if n>1}
            for path,h in zip(paths,images[name]):
                if h in dup:
                    label=Path(path.replace("/images/","/labels/")).with_suffix(".txt")
                    dup[h].append([Path(path).name,sha(label) if label.exists() else None])
            report["duplicates"]=dup
    report["images"]={k:[len(h),len(set(h))] for k,h in images.items()}
    report["train_val_overlap"]=len(set(images["v8_dual_train"]) & set(images["surface_val"]+images["aerial_val"]))
    s,a=[torch.load(cfg[k]["path"],map_location="cpu",weights_only=True)["state_dict"] for k in ("temporal","aerial_temporal")]
    report["identical"]=s.keys()==a.keys() and all(torch.equal(s[k],a[k]) for k in s)
    cache=v/"video_clip_clean/aligned_video_clean.pt"
    assert sha(cache)==read("oof_layer2_combined.json")["cache_sha256"]
    data=torch.load(cache,map_location="cpu",weights_only=False)
    g=list(data["g"])
    y=np.asarray(data["y"],dtype=int)
    x=np.concatenate([data[k] for k in ("X_sw22","X_sw16","X_r222")],axis=1).astype(np.float32)
    folds,_=assign_group_folds(g,y.tolist(),5)
    report["folds"]={k:[folds[k],n] for k,n in Counter(g).items()}
    blocked=load_blocked_groups()
    report["blocked"]=[len(blocked),sorted({identity(i) for i in g}&blocked)]
    for name,groups in [("as_saved",g),("merge_921312",["dvids:okinawa_watercraft_2024" if i=="dvids:921312" else i for i in g])]:
        *_,m=evaluate_scale_oof(x,y,groups,list(data["v"]),wd=.4,pair_w=.6,steps=400,lr=.05,device="cpu")
        report[name]=m
    if torch.cuda.is_available():
        *_,m=evaluate_scale_oof(x,y,g,list(data["v"]),wd=.4,pair_w=.6,steps=400,lr=.05,device="cuda:0")
        report["cuda_saved_groups"]=m
    return report

if __name__=="__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))
