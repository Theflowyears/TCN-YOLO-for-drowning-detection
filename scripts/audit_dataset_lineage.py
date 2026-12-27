"""Rebuild the historical detector inventory. Never change legacy lists or weights."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import re
import yaml

ROOT = Path(__file__).resolve().parents[1]
J = ROOT/"outputs/joint"
C = ROOT/"configs/cooperative_replay.json"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect(path):
    label = Path(str(path).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt")
    if label == path.with_suffix(".txt") or not label.is_file():
        raise ValueError(f"missing annotation {path}")
    rows = label.read_text().splitlines()
    for line in rows:
        cat, *v = line.split()
        if cat != "0" or len(v)!=4 or not all(0<=float(t)<=1 for t in v) or min(map(float,v[2:]))<=0:
            raise ValueError(f"invalid person label: {label}")
    return dict(path=path.as_posix(), sha256=sha(path), labels_sha256=sha(label), boxes=len(rows))


def balanced_subset(kept):
    sources = {'train_local', 'train_ext', 'seadronessee_train', 'complexsea_train'}
    primary = [r for r in kept if r['source'] in sources]
    aerial = [r for r in kept if r['source'].startswith('DJI_0915_') and r['boxes']]
    return primary + aerial[::17]


def audit(out):
    cfg = json.loads(C.read_text())
    weights = {}
    for name in ("temporal", "aerial_temporal", "detector", "review_weights", "pose_weights"):
        digest = sha(ROOT/cfg[name]["path"])
        if digest != cfg[name]["sha256"]:
            raise ValueError(f"hash mismatch {name}")
        weights[name] = digest
    manifest = J/"maritime-waterborne-rescue-diagnostic.json"
    forbidden = json.loads(manifest.read_text())
    if sha(manifest) != cfg["manifest_sha256"]:
        raise ValueError("changed diagnostic manifest")
    lists = {name:(J/name/"train.txt").read_text().splitlines() for name in
             ("maritime_pretraining", "maritime_small_targets", "synbase_weather_mix")}
    held = set(json.loads((J/"synbase-weather-mobdrone-test.json").read_text())["by_clip"])
    overlaps, candidate, quarantine = {}, {}, []
    for name, paths in lists.items():
        for line, raw in enumerate(paths, 1):
            p = Path(raw)
            if not p.stem.startswith("DJI_"):
                if p.parent.name in ("seadronessee_train","complexsea_train","train_ext","train_local") or "afo_person_sample" in raw:
                    candidate[(p.parent.name,p.stem)] = p
                continue
            vid, index = p.stem.removesuffix("_tile").rsplit("_",1)
            if vid in held or not vid.startswith("DJI_0915_"):
                key = (vid,int(index))
                row = overlaps.setdefault(key,dict(video=vid,frame=int(index),lists={},
                    in_diagnostic=any(Path(q["video"]).stem==vid and q["start_frame"]<=int(index)<q["end_frame"]
                                      for q in forbidden)))
                row["lists"][name] = line
                continue
            ident = (vid.replace("0007_40m","0007_40"),int(index))
            if ident not in candidate or candidate[ident].stem.endswith("_tile"):
                candidate[ident] = p
    mirror = J/"person_clean_mirror/images"
    for s in ("train_ext","train_local"):
        for path in sorted((mirror/s).glob("*.jpg")):
            candidate[(s,path.stem)] = path
    val = sorted((mirror/"val_clean").glob("*.jpg"))
    test = sorted((mirror/"test_clean").glob("*.jpg"))
    out.mkdir(parents=True,exist_ok=False)
    (out/"leaks.json").write_text(json.dumps(list(overlaps.values()),indent=1))
    def checked(p):
        try:
            return inspect(p)
        except (OSError,ValueError) as error:
            return {"path":str(p),"error":str(error)}
    kept, seen, denied = [],set(),set()
    with ThreadPoolExecutor(4) as pool:
        for p in val+test:
            denied.add(sha(p))
        with (out/"sources.jsonl").open("w",encoding="utf8") as f:
            for (group,index), obj in zip(candidate,pool.map(checked,candidate.values()),strict=True):
                digest = obj.get("sha256")
                obj.update(source=group, source_index=index)
                if not digest or digest in denied or digest in seen:
                    quarantine.append(obj)
                    continue
                seen.add(digest)
                kept.append(obj)
                print(json.dumps(obj),file=f)
    (out/"excluded.json").write_text(json.dumps(quarantine,indent=1))
    # Separate research lists. Exclude archives with non-commercial or unresolved rights.
    for profile,subset in (("pilot",kept),("pilot_small",kept[::8]),
                           ("balanced",balanced_subset(kept))):
        train = [r["path"] for r in subset if "afo_person_sample" not in r["path"]
                 and not r["path"].endswith("_tile.jpg")]
        for name,seq in (("train",train),("val",map(lambda x:x.as_posix(),val))):
            (out/f"{profile}_{name}.txt").write_text("\n".join(seq)+"\n")
        (out/f"{profile}.yaml").write_text(yaml.safe_dump(dict(path=out.resolve().as_posix(),
            train=(out/f"{profile}_train.txt").resolve().as_posix(),
            val=(out/f"{profile}_val.txt").resolve().as_posix(), names=["Person"])))
    summary = dict(weights=weights, manifest=sha(manifest),leaked_frames=len(overlaps),
        by_video=dict(Counter(v for v,_ in overlaps)), diagnostic_overlap=sum(v["in_diagnostic"] for v in overlaps.values()),
        candidates=len(candidate), distinct_files=len(kept), excluded=len(quarantine),
        tile_only=sum(r["path"].endswith("_tile.jpg") for r in kept),
        sources=dict(Counter(r["source"] for r in kept)),
        status="pilot only; semantic review, cross-archive near duplicates and independent field groups pending")
    (out/"audit.json").write_text(json.dumps(summary,indent=2))
    print({k:v for k,v in summary.items() if k not in ("weights","sources")})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    audit(ap.parse_args().out)

