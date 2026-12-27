"""R05 evidence audit. The publisher's person boxes are not behavioral labels."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from reset_history import REG, read, sha, registry

OUT = REG / "reset_r05"
MOB = Path("data/external/mobdrone_video_expanded")


def lines(path):
    return map(json.loads,path.read_text(encoding="utf8").splitlines())


def publisher_boxes(stems):
    source = read(MOB/"source.json")
    file = MOB/"annotations_person_coco_classes.json"
    with file.open("rb") as stream:
        if source["annotation_md5"] != "md5:"+hashlib.file_digest(stream,"md5").hexdigest():
            raise ValueError("annotation digest")
    data = read(file)
    person, = [r["id"] for r in data["categories"] if r["name"] == "person"]
    index = {}
    for im in data["images"]:
        stem,i = Path(im["file_name"]).stem.rsplit("_",1)
        if stem in stems:
            index[im["id"]] = (stem,int(i),im["width"],im["height"])
    boxes = defaultdict(list)
    for ann in data["annotations"]:
        if ann["image_id"] not in index or ann["category_id"] != person:
            continue
        stem,i,w,h = index[ann["image_id"]]
        attr = ann["attributes"]
        key = attr.get("track_id")
        if type(key)!=int or key<0 or attr.get("occluded") or ann.get("iscrowd"):
            continue
        x,y,bw,bh = ann["bbox"]
        boxes[stem,i].append((key, [x/w,y/h,(x+bw)/w,(y+bh)/h],attr.get("keyframe")))
    return source,boxes


def iou(a,b):
    x,y,r,s=a
    l,t,u,v=b
    overlap=max(0,min(r,u)-max(x,l))*max(0,min(s,v)-max(y,t))
    return overlap/((r-x)*(s-y)+(u-l)*(v-t)-overlap)


def build():
    summary=read(REG/"reset_history/summary.json")
    for path,digest in summary["inputs"].items():
        if sha(Path(path))!=digest:
            raise ValueError("stale historical inputs")
    sources=registry("sources","sha")
    traces=registry("identity_trace","track")
    wanted=defaultdict(list)
    for w in lines(REG/"reset_history/windows.jsonl"):
        if w["action"]=="recover_original_evidence":
            tid=w["track"]
            if traces[tid]["batch"]!="R05" or w["source_sha256"]!=traces[tid]["source_sha256"]:
                raise ValueError("mismatched source")
            wanted[tid].append(w)
    if sum(map(len,wanted.values()))!=83:
        raise ValueError("unexpected prior count")
    frames={}
    for f in lines(REG/"frames.jsonl"):
        if f["track"] in wanted:
            frames[f["track"],f["frame"]]=json.loads(f["box"])
    stems={Path(traces[t]["source_file"]).stem for t in wanted if traces[t]["view"]=="aerial"}
    pub,boxes=publisher_boxes(stems)
    members={Path(m["member"]).stem:m["sha256"] for m in pub["members"]}
    checked=set()
    covered=set()
    matches=defaultdict(list)
    details=[]
    observations=[]
    for tid,windows in wanted.items():
        trace=traces[tid]
        h=trace["source_sha256"]
        s=sources[h]
        path=Path(s["path"])
        if h not in checked and sha(path)!=h:
            raise ValueError("source file changed")
        checked.add(h)
        mob=trace["view"]=="aerial"
        gaps=["independent_actor_role","event_start_end","approved_training_split"]
        if mob:
            if members[path.stem]!=h:
                raise ValueError("MOBDrone source hash")
            evidence=dict(source=pub["source"],license_hint=pub["license"],annotation_md5=pub["annotation_md5"])
        else:
            side=Path(trace["sidecar"])
            sidecar=read(side)
            if sha(side)!=trace["sidecar_sha256"] or sidecar["sha256"]!=h:
                raise ValueError("DVIDS provenance")
            evidence=dict(source=sidecar["source"],license_hint=sidecar["rights"],sidecar_sha256=sha(side))
            gaps.append("independent_person_boxes")
        ids=sorted({i for w in windows for i in w["frames"]})
        if ids!=trace["observed_original_frames"] or ids[-1]>=s["nframes"]:
            raise ValueError("frame sequence mismatch")
        votes=Counter()
        for i in ids:
            covered.add((h,i))
            box=frames[tid,i]
            candidates=sorted(((iou(box,b),key,kf) for key,b,kf in boxes[path.stem,i]),reverse=True)
            matched=None
            if candidates and candidates[0][0]>=.30 and (len(candidates)==1 or candidates[0][0]-candidates[1][0]>=.10):
                matched=candidates[0][1]
                matches[h,i,matched].append(tid)
                votes[matched]+=1
            observations.append(dict(track=tid,frame=i,nominal_time=i/s["fps"],box=box,source_sha256=h,
                                     publisher_track=matched,best_iou=candidates[0][0] if candidates else None,
                                     publisher_keyframe=candidates[0][2] if matched is not None else None))
        stable=mob and len(votes)==1 and sum(votes.values())==len(ids)
        if mob and not stable:
            gaps.append("consistent_publisher_id")
        details.append(dict(track=tid,view=trace["view"],session=trace["session"],source_sha256=h,
                            file=path.name,**evidence, windows=[w["window"] for w in windows],
                            frames=ids,nominal_first_last_sec=[ids[0]/s["fps"], ids[-1]/s["fps"]],
                            proposed_only=trace["proposed_role"], historical_note=trace["historical_note"],
                            publisher_track_votes=votes,continuous_sampled_id=stable,gaps=gaps,
                            event=None,verified_role=None,eligible=False))
    conflicts={t for group in matches.values() if len(group)>1 for t in group}
    for row in details:
        if row["track"] in conflicts:
            row["continuous_sampled_id"]=False
            row["gaps"].append("shared_publisher_id")
    stats=dict(tracks=len(details),windows=sum(len(t["windows"]) for t in details),sources=len(checked),
               observations=len(observations),unique_frames=len(covered),same_id_tracks=sum(r["continuous_sampled_id"] for r in details),
               matched_observations=sum(x["publisher_track"] is not None for x in observations),
               matched_keyframes=sum(x["publisher_keyframe"] is True for x in observations),
               conflicts=sorted(conflicts),views=Counter(t["view"] for t in details),
               historical_notes=sum(bool(t["historical_note"]) for t in details),
               approved_frames=0,weak_frames=0,blind_events=0,code=sha(Path(__file__)),
               criteria="Sampled publisher boxes: IoU >=0.30, margin >=0.10. Nominal frame/fps is not event time. No behavior truth inferred.")
    return stats,details,observations


if __name__=="__main__":
    stats,details,observations=build()
    OUT.mkdir(exist_ok=True)
    for name,data in (("tracks",details),("observations",observations)):
        (OUT/(name+".jsonl")).write_text("".join(json.dumps(x)+"\n" for x in data),encoding="utf8")
    (OUT/"summary.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    print(stats)
