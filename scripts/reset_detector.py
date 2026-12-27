"""Read-only audit of historical detector training images. No labels are approved."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import cv2

from v3_detector_audit import sha
from v3_sources_similarity import fingerprint, band_keys

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "outputs/experiments"
OUT = EX / "dual_v3/registry/reset_detector"
DATA = ROOT.parent / "drone-rescue-detection/data"


def label_path(image):
    parts = list(image.parts)
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def label_issues(label):
    if not label.is_file():
        return ["missing_label"]
    issues = set()
    seen = set()
    for line in label.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            cls, x, y, w, h = map(float, line.split())
        except ValueError:
            issues.add("malformed")
            continue
        if cls != 0:
            issues.add("class_mapping")
        if not (0 < w <= 1 and 0 < h <= 1 and w/2-1e-5 <= x <= 1-w/2+1e-5
                and h/2-1e-5 <= y <= 1-h/2+1e-5):
            issues.add("box_bounds")
        box = (cls, x, y, w, h)
        if box in seen:
            issues.add("duplicate_label")
        seen.add(box)
    if not seen and not issues:
        issues.add("empty_check_negative")
    return sorted(issues)


def lines(path):
    return [Path(x) for x in path.read_text(encoding="utf-8-sig").splitlines() if x]


def references():
    for domain in ("aerial", "surface"):
        for path in lines(EX / f"joint_1216/detection_v8/{domain}_val.txt"):
            yield "project_" + domain, path
    for folder in ("external/skpalu/images", "raw/traindata2/images", "raw/drowing(DST1005)/images"):
        for split in ("val", "valid", "test", "validation"):
            for path in sorted((DATA / folder / split).rglob("*")):
                if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    yield "upstream_" + split, path


def compare(entries):
    """Mark both members of each pair, including when only the later row has holdout risk."""
    index = defaultdict(list)
    matches = defaultdict(dict)

    def mark(i, j, distance):
        pool, path, h, _ = entries[j]
        key = pool + ("_exact" if entries[i][2] == h else "_near")
        value = (distance, str(path))
        if key not in matches[i] or value < matches[i][key]:
            matches[i][key] = value

    for i, (pool, path, h, dh) in enumerate(entries):
        keys = list(band_keys(dh))
        if pool == "train":
            for j in {j for k in keys for j in index[k]}:
                distance = (dh ^ entries[j][3]).bit_count()
                if distance <= 4:
                    mark(i, j, distance)
                    if entries[j][0] == "train":
                        mark(j, i, distance)
        for k in keys:
            index[k].append(i)
    return matches


def inspect(path, digest, info, matches):
    label = label_path(path)
    label_hash = sha(label) if label.exists() else None
    flags = set(info.get("flags", []))
    issues = label_issues(label)
    refs = [ROOT / p for p in info.get("upstream", [])]
    if info:
        if not refs or not all(p.is_file() and sha(p) == digest for p in refs):
            flags.add("source_mismatch")
        if info["image_sha256"] != digest or info["label_sha256"] != label_hash:
            flags.add("changed")
    if any(m.endswith("_exact") for m in matches):
        disposition = "exclude_exact"
    elif flags & {"derived_or_crop", "synthetic", "publisher_holdout_path", "changed", "source_mismatch"}:
        disposition = "exclude_provenance"
    elif matches:
        disposition = "isolate_similarity"
    elif issues:
        disposition = "check_labels"
    else:
        disposition = "check_rights_session_and_roles"
    return dict(path=str(path), sha256=digest, label_sha256=label_hash,
                pool=info.get("pool", "other_train"), upstream=info.get("upstream", []),
                flags=sorted(flags), label_issues=issues, nearest=matches,
                disposition=disposition, approved=False)


def main():
    cv2.setNumThreads(1)
    lineage = EX / "dual_v3/reports/detector_lineage.jsonl"
    manifest = EX / "dual_v2/unique_train.txt"
    staged = EX / "dual_v2/unlinked_staged.txt"
    records = {Path(r["path"]): r for r in map(json.loads, lineage.read_text(encoding="utf8").splitlines())}
    train = lines(manifest)
    if set(records) != set(lines(staged)) or not set(records).issubset(train):
        raise ValueError("staged lineage mismatch")
    refs = list(references())
    items = refs + [("train", p) for p in train]
    with ThreadPoolExecutor(4) as executor:
        entries = [(k, p, h, dh) for (k, p), (h, dh) in
                   zip(items, executor.map(fingerprint, (p for _, p in items)))]
        matches = compare(entries)
        def audit(i):
            _, p, h, _ = entries[i]
            return inspect(p, h, records.get(p, {}), matches.get(i, {}))
        rows = list(executor.map(audit, range(len(refs), len(entries))))
    OUT.mkdir(exist_ok=True, parents=True)
    traces = [r for r in rows if Path(r["path"]) in records]
    held = [r for r in traces if "publisher_holdout_path" in r["flags"]]
    # Independent SHA lookup catches cross-pool exposure hidden by renaming.
    by_digest = defaultdict(list)
    for _, path, h, _ in entries[:len(refs)]:
        by_digest[h].append(str(path))
    overlap = []
    for row in rows:
        paths = by_digest.get(row["sha256"], [])
        if not paths:
            continue
        if row["disposition"] != "exclude_exact":
            raise ValueError("exact overlap escaped quarantine")
        overlap.append(dict(path=row["path"], sha256=row["sha256"],
                            pool=Path(row["path"]).parent.parent.name,
                            prior_flag="publisher_holdout_path" in row["flags"],
                            matching_paths=paths))

    def save(name, records):
        target = OUT / (name + ".jsonl")
        target.write_text("".join(json.dumps(x, sort_keys=True)+"\n" for x in records), encoding="utf8")
        return sha(target)
    result = dict(inputs={p.name:sha(p) for p in [manifest, lineage, staged]},
                  manifests={name:save(name, selected) for name,selected in
                             [("audit", rows), ("holdout", held), ("exact_overlap", overlap),
                              ("quarantine", [r for r in rows if r["disposition"].startswith(("exclude","isolate"))])]},
                  reference_images=Counter(k for k,p in refs),
                  exact_pools=Counter(r["pool"] for r in overlap),
                  newly_detected_pools=Counter(r["pool"] for r in overlap if not r["prior_flag"]),
                  holdout_pools=Counter(r["pool"] for r in held),
                  holdout_confirmed=sum(any(k.startswith("upstream_") and k.endswith("_exact")
                                             for k in r["nearest"]) for r in held),
                  approved_from_this_audit=0, clean_baseline=None,
                  notes="Byte equality confirms exposure to local splits, not official publisher provenance. "
                        "dHash <=4 candidates are held for investigation, not proven duplicates. "
                        "No original session or licensing approval inferred from file paths.")
    for key, selected in [("train",rows), ("traced",traces)]:
        result[key] = dict(count=len(selected), unique=len({r["sha256"] for r in selected}),
                           disposition=Counter(r["disposition"] for r in selected),
                           flags=Counter(f for r in selected for f in r["flags"]),
                           labels=Counter(f for r in selected for f in r["label_issues"]),
                           matches=Counter(k for r in selected for k in r["nearest"]),
                           exact_reserved=sum(any(k!="train_exact" and k.endswith("_exact")
                                                  for k in r["nearest"]) for r in selected))
    (OUT/"summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
