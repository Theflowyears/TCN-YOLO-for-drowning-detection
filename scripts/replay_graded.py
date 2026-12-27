"""Recompute event histories for verified, existing diagnostic caches only."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import json
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]
from scripts.compare_joint_gates import infer
from scripts.run_joint_video import file_sha256, read_manifest
from drone_rescue.inference.cooperation import make_track_gate, pose_adjusted_risk, SignalGate, match_people, match_signals, route_heads
from drone_rescue.temporal.tcn import load_tcn_checkpoint
from drone_rescue.evaluation.graded import measure, transitions, Policy
from drone_rescue.data.manifest import source_group_identity

J = ROOT/"outputs/joint"


def resize_history(row, length):
    """Adapt track histories without looking past the currently scored observation."""
    if not row["evidence"] or row["mask"].shape[1]==length:
        return row
    features=row["features"]
    output=features.new_zeros((len(features),length,features.shape[-1]))
    masks=torch.zeros((len(features),length),dtype=torch.bool)
    previous={}
    for i,(t,k,*_) in enumerate(row["evidence"]):
        sample=features[i][row["mask"][i].bool()]
        old=previous.get(k)
        if old is not None and t>old[0] and (t-old[0])/row["fps"]<=.40001:
            prior=old[1]
            overlap=min(len(prior),len(sample)-1)
            if overlap and torch.allclose(prior[-overlap:],sample[-overlap-1:-1],atol=1e-5):
                sample=torch.cat([prior[:-overlap],sample])
        sample=sample[-length:]
        output[i,:len(sample)]=sample
        masks[i,:len(sample)]=True
        previous[k]=(t,sample)
    return {**row,"features":output,"mask":masks}


def rebuild(row, surface, aerial, people, poses, temporal_weight=None):
    if surface[1]["window"]!=aerial[1]["window"]:
        raise ValueError("different model windows")
    row=resize_history(row,surface[1]["window"])
    boxes=defaultdict(dict)
    for f,k,_,_,box in row["evidence"]:
        boxes[f][k]=box
    persons={f:match_people(b,people[str(f)]) for f,b in boxes.items()}
    signals={f:match_signals(b,poses[str(f)]) for f,b in boxes.items()}
    gates,arms={},{}
    heads=[infer(row,model,cfg["temperature"]) for model,cfg in (surface,aerial)]
    evidence=[]
    for (f,k,c,_,box),s,a in zip(row["evidence"],*heads,strict=True):
        w,l=route_heads(box,s,a)
        gate=gates.setdefault(k,make_track_gate(row["config"]["confidence"],temporal_weight))
        verified=k in persons[f]
        t=f/row["fps"]
        d=gate.update(t,box,c,w,l,verified=verified)
        arm=arms.setdefault(k,SignalGate())
        score=pose_adjusted_risk(arm,t,k in signals[f],d,temporal_weight)
        evidence.append(dict(frame=f,track=k,box=box,time=t,confidence=c,surface=s,aerial=a,
            window=w,latest=l,reason=d.reason,action=d.action,risk=score,reliability=d.reliability,
            verified=verified,raised=k in signals[f]))
    return evidence


def grade(rows,policy):
    for row in rows:
        row["graded"]=transitions(row["evidence"],row["fps"],row["frame_count"],policy)
    return {level:measure(rows,level) for level in ("yellow","red")}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/cooperative_replay.json")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--calibrate",action="store_true")
    parser.add_argument('--validation-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(3)
    cfg=json.loads(args.config.read_text())
    if cfg.get("secondary_detector"):
        raise ValueError("single-detector cache cannot reproduce dual YOLO proposals")
    manifest=J/"maritime-waterborne-rescue-diagnostic.json"
    digest=file_sha256(manifest)
    people=json.loads((J/"coop_review.json").read_text())
    poses=json.loads((J/"coop_joints.json").read_text())
    if any(r["manifest"]!=digest or r["weights"]!=cfg[key]["sha256"]
           for r,key in [(people,"review_weights"),(poses,"pose_weights")]) or digest!=cfg["manifest_sha256"]:
        raise ValueError("incorrect evidence cache")
    models=[]
    for k,view in (("temporal","surface"),("aerial_temporal","aerial")):
        weights=ROOT/cfg[k]["path"]
        if file_sha256(weights)!=cfg[k]["sha256"]:
            raise ValueError(k)
        model,meta=load_tcn_checkpoint(weights)
        if meta.get("branch")!=view or not meta.get("training_groups") or meta.get("feature_profile")!="local_flow_v1":
            raise ValueError("missing branch provenance")
        models.append((model,meta))
    training={source_group_identity(g) for _,m in models for g in m["training_groups"]}
    traces={'val':[]} if args.validation_only else {'val':[],'test':[]}
    for i,entry in enumerate(read_manifest(manifest)):
        if args.validation_only and entry['split']!='val':
            continue
        row=torch.load(J/"coop_cache"/f"{i:03}.pt",weights_only=True,map_location="cpu")
        if (row["manifest"]!=digest or row["detector"]!=cfg["detector"]["sha256"]
            or any(cfg[k]!=v for k,v in row["config"].items())
            or any(row[k]!=v for k,v in entry.items() if k!="video")
            or source_group_identity(row["group"]) in training):
            raise ValueError("incompatible evidence or training overlap")
        out={k:v for k,v in row.items() if k not in ("mask","features","video","evidence")}
        out["evidence"]=rebuild(row,*models,people["rows"][i],poses["rows"][i],cfg.get("temporal_weight"))
        traces[row["split"]].append(out)
    policy=Policy(**cfg.get("graded",{}))
    trials=[]
    if args.calibrate:
        # The repeated regression clips never take part in selection.
        for yellow,votes in ((.45,2),(.58,2),(.72,2),(.72,3),(.78,3),(.82,4),(.85,4)):
            for red in (.78,.86,.92,.96):
                for credit in (3,5,7,9):
                    for fast in (4,10):
                        if yellow>=red:
                            continue
                        p=Policy(suspect=yellow,confirm=red,credit=credit,fast=fast,votes=votes)
                        m=grade(traces["val"],p)
                        a,b=m["yellow"],m["red"]
                        key=(b["false_per_minute"]<=1,b["hits"],-b["false_alerts"],
                             a["hits"],-a["false_alerts"],-a.get("duplicate",0),
                             -b.get("duplicate",0),red,credit)
                        trials.append((key,p,m))
        policy=max(trials,key=lambda x:x[0])[1]
    results={split:grade(rows,policy) for split,rows in traces.items()}
    report=dict(policy=asdict(policy),config_sha256=file_sha256(args.config),
        diagnostic_only=True,metrics=results,validation_trials=len(trials),traces=traces)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,allow_nan=False))
    print(report["policy"],results)


if __name__=="__main__":
    main()

