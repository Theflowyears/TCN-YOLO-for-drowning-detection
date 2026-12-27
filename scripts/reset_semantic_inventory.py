"""Audit cached V2 video descriptors without treating group names as original frame IDs."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from prepare_dual import canonical, O, V, sha, read
from train_dual import limit

OUT = O.parent / "dual_v3/registry/reset_semantic_inventory"
RAW = V / "video_clip_clean/aligned_video_clean.pt"
HASHES = {
    RAW: "4a24a94fbc7bfd92d6cd0cae29b7b873dfcabaf3e1cbf03d355701edbd5ead4c",
    O/"semantic.pt": "8a595f99b4ae8438a4fcf0302dd5ab88834f292ab95be95f7243d2663f25a6ec",
    O/"video.pt": "c2d70a4bad445c8d29a4ad0668a58f19602ce0565091e416d26c573f7d46c4f5",
    O/"paired_raw.pt": "30a8f9faa12d2281bd069dde1a63f92cae9813b0686f4a74ab2943d6848fa53c"
}


def descriptors(payload):
    cols = []
    n = len(payload["g"])
    for k, dim in (("X_sw22",768),("X_sw16",768),("X_r222",512)):
        x = np.asarray(payload[k])
        if x.shape != (n,dim) or not np.isfinite(x).all():
            raise ValueError(k)
        cols.append(x)
    return [hashlib.sha256(x.tobytes()).hexdigest()
            for x in np.concatenate(cols,axis=1).astype("<f4")]


def rows_for(payload):
    return list(zip(descriptors(payload),payload["g"],payload["v"],payload["r"],
                    map(int,payload["y"]),strict=True))


def conflicts(rows, field):
    return len({r[field] for r in rows}) > 1


def reconcile(original, stage, actual, ids):
    if len(original)!=len(stage) or len(actual)!=len(ids) or len(set(ids))!=len(ids):
        raise ValueError("row count mismatch")
    for (h,group,*labels),normalized in zip(original, stage):
        if (h, canonical(group), *labels) != normalized:
            raise ValueError("changed original descriptors or labels")
    for i,j in enumerate(ids):
        if actual[i] != stage[j]:
            raise ValueError("unexpected reordered descriptor or metadata")


def summarize(rows):
    by_key = defaultdict(list)
    for row in rows:
        by_key[row["descriptor_sha256"]].append(row)
    return dict(windows=len(rows), groups=len({r["group"] for r in rows}),
                positive=sum(r["label"] for r in rows),
                positive_groups=len({r["group"] for r in rows if r["label"]}),
                positive_roles=Counter(r["role"] for r in rows if r["label"]),
                proxy_labels=sum(r["role"]=="proxy_float" for r in rows),
                distinct_features=len(by_key), extra_equal_features=len(rows)-len(by_key),
                cross_group_equal_features=sum(conflicts(g,"group") for g in by_key.values()),
                cross_label_equal_features=sum(conflicts(g,"label") for g in by_key.values()))


def audit():
    for path,digest in HASHES.items():
        if sha(path)!=digest:
            raise ValueError(f"changed archive {path}")
    run = read(O/"video.run.json")
    if list(run["spec"]["inputs"].values()) != [HASHES[O/"video.pt"]]:
        raise ValueError("training input mismatch")
    with torch.serialization.safe_globals([np._core.multiarray._reconstruct, np.dtype, np.ndarray,
                                           type(np.dtype("float32")),type(np.dtype("int64"))]):
        original,stage,actual,paired = [torch.load(p,map_location="cpu",weights_only=True) for p in HASHES]
    ids = limit(stage["g"])
    features = rows_for(actual)
    reconcile(rows_for(original),rows_for(stage),features,ids)
    if paired["source_manifest_sha256"] != sha(O/"manual.json"):
        raise ValueError("mismatched linked raw sample register")
    links = set(descriptors(paired))
    rows = []
    seen = {}
    for i,(key,group,view,role,label) in enumerate(features):
        rows.append(dict(input_index=i,original_index=ids[i], original_group=original["g"][ids[i]],
                         group=group,view=view,role=role,label=label,descriptor_sha256=key,
                         first_same_feature=seen.setdefault(key,i), paired_feature_match=key in links,
                         source_sha256=None,track_id=None,frame_ids=None,eligible=False,
                         action="discard_proxy_label" if role=="proxy_float" else "reconstruct_from_original"))
    groups = []
    for group in sorted(set(actual["g"])):
        groups.append(dict(group=group,**summarize([r for r in rows if r["group"]==group])))
    summary = dict(inputs={k.as_posix():v for k,v in HASHES.items()},code=sha(Path(__file__)),
                   totals=summarize(rows),views={v:summarize([r for r in rows if r["view"]==v])
                                                 for v in sorted(set(actual["v"]))},
                   raw_comparison_windows=len(paired["records"]),
                   raw_comparison_feature_matches=sum(r["paired_feature_match"] for r in rows),
                   historical_only=True, true_unique_frames=None, traceable_original_frames=0,
                   clean_windows=0, clean_baseline=None, engineering_minimum=1324,
                   remaining_if_only_this_cohort=1324,
                   note="Feature equality alone does not establish identical originals. No frame IDs, actors, source hashes or reviewed labels in this training cache. Rebuild from verified originals. Formal multiplier pending.")
    return rows, groups, summary


if __name__ == "__main__":
    rows, groups, summary = audit()
    OUT.mkdir(parents=True,exist_ok=True)
    for name,data in (("windows",rows),("groups",groups)):
        (OUT/(name+".jsonl")).write_text("".join(json.dumps(row)+"\n" for row in data),encoding="utf8")
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(summary["totals"],summary["views"])
