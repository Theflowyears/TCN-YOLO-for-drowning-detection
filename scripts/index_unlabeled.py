"""Recover the frame identities of publisher training-day motion features."""
import argparse
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import re
import sys

import cv2
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.historical_holdouts import protection
BASE=ROOT/"outputs/joint/maritime_pretraining"
DATA=ROOT/"data/external/mobdrone_video_expanded"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--exclude",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    approved=json.loads(args.exclude.read_text())
    protected=protection(ROOT/'outputs/joint',approved)
    if protected['missing']:
        raise ValueError('incomplete historical holdout inventory')
    if protected['excluded']:
        raise ValueError('supervised inputs overlap historical evaluation')
    supervised={x['sha256'] for x in approved} | set(protected['blocked']['hash'])
    catalog=json.loads((DATA/"source.json").read_text())
    annotations=(DATA/"annotations_person_coco_classes.json").read_bytes()
    if "md5:"+hashlib.md5(annotations).hexdigest()!=catalog["annotation_md5"]:
        raise ValueError("COCO digest mismatch")
    data=json.loads(annotations)
    person=next(c["id"] for c in data["categories"] if c["name"]=="person")
    tracks=defaultdict(list)
    for a in data["annotations"]:
        track=a.get("attributes",{}).get("track_id")
        if a["category_id"]==person and not a.get("iscrowd") and track is not None:
            tracks[a["image_id"]].append((track,a["bbox"]))
    idx=defaultdict(dict)
    for item in data["images"]:
        clip,n=Path(item["file_name"]).stem.rsplit("_",1)
        if clip.startswith("DJI_0915_"):
            clip=clip.replace("0007_40m","0007_40")
            idx[clip][int(n)]=item
    src=torch.load(BASE/"unlabeled_motion.pt",map_location="cpu",weights_only=True)
    windows=[]
    for m in catalog["members"]:
        clip=Path(m["member"]).stem
        path=DATA/(clip+".mp4")
        if not clip.startswith("DJI_0915_"):
            raise ValueError("unexpected publisher recording day")
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=m["sha256"]:
                raise ValueError(path)
        cap=cv2.VideoCapture(str(path))
        fps=cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        seq=defaultdict(list)
        for n in range(0,len(idx[clip]),max(1,round(fps/15))):
            image=idx[clip][n]
            for track,(x,y,w,h) in tracks[image["id"]]:
                if min(x+w,image["width"])>max(0,x) and min(y+h,image["height"])>max(0,y):
                    seq[track].append(n)
        for track,nums in seq.items():
            buf=[]
            for n in nums:
                if buf and (n-buf[-1])*30/fps>6:
                    buf=[]
                buf.append(n)
                if len(buf)==16:
                    windows.append(dict(clip=clip,sha256=m["sha256"],frames=buf,track=track,fps=fps))
                    buf=buf[8:]
    if [w["clip"] for w in windows]!=src["clips"]:
        raise ValueError(f"window provenance reconstruction mismatch: {len(windows)}")
    keep=[i for i,w in enumerate(windows) if w['sha256'] not in supervised
          and w['clip'].casefold() not in protected['blocked']['video']]
    clips=[windows[i]["clip"] for i in keep]
    # Same within-day validation split as pretrain_motion_tcn. This is not an independent test.
    groups=[re.sub(r"m_\d+$","m",c) for c in clips]
    val=set(sorted(set(groups))[3::12])
    ids=set()
    with (args.out/"windows.jsonl").open("w") as out:
        for i,g in zip(keep,groups,strict=True):
            row=windows[i]
            row["split"]="val" if g in val else "train"
            if g not in val:
                ids.update((row["sha256"],n) for n in row["frames"])
            print(json.dumps(row),file=out)
    torch.save(dict(features=src["features"][keep],clips=clips,feature_profile=src["feature_profile"],
                    source_groups=["mobdrone:official_training"]),args.out/"pretrain.pt")
    result=dict(original_windows=len(windows),kept=len(keep),distinct_train_frames=len(ids),clips=len(set(clips)))
    (args.out/"summary.json").write_text(json.dumps(result))
    print(result)


if __name__=="__main__":
    main()

