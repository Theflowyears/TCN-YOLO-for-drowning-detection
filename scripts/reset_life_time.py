"""Compare source-clock intervals only. No actor correspondence or new supervision."""
from collections import Counter
import json
from pathlib import Path

from v3_pool_link import DIR, REV, BASE, DIGEST, catalog, read, sha, verified_files, youtube

INPUT = BASE.parent / "reset_lifeguard/intervals.jsonl"
EXPECTED = "40d129f202affd7e89339b8404fc5fe34626117fae2bbe72d6abcbfbe69a98c1"
OUT = BASE.parent / "reset_life_time"


def intersection(a, b, c, d):
    if not (a < b and c < d):
        raise ValueError("empty time interval")
    return max(0, min(b, d) - max(a, c))


def union_seconds(intervals):
    stop = 0
    total = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(start, stop))
        stop = max(stop, end)
    return round(total, 4)


def align(row, clip, hydro, reviews):
    first, last = row["first"], row["last"]
    if not 0 <= first <= last < clip["frames"] or last-first+1 != row["frames"]:
        raise ValueError("bad frame interval")
    start, stop = clip["start"] + first/30, clip["start"] + (last+1)/30
    result = dict(row, nominal_seconds=[start,stop], clock_error=clip["duration_error"],
                  blind=False, weak=False, actor_verified=False)
    if hydro is None:
        return dict(result, status="no_hydro_source")
    uid = hydro["clip_id"]
    result.update(hydro_id=uid, assisted=uid in reviews, review=reviews.get(uid,{}).get("verdict"))
    if hydro["start_sec"] != 0 or hydro["label"] != "distress" or len(hydro["events"]) != 1:
        raise ValueError("unexpected source mapping")
    e, = hydro["events"]
    a, b = e["start"], e["end"]
    contact = e.get("contact")
    points = [p["t"] for p in e.get("victim",[]) if start <= p["t"] < stop and a <= p["t"] < b]
    overlap = intersection(start,stop,a,b)
    fraction = overlap/(stop-start)
    if clip["duration_error"] > .1:
        status = "clock_conflict"
    elif row["label"] == "swim":
        status = "swim_during_event" if overlap else "swim_outside_event"
    elif not overlap:
        status = "drown_disjoint"
    elif fraction >= 1-1e-8:
        status = "drown_contained"
    else:
        status = "drown_partial"
    return dict(result, status=status, event=[a,b], overlap_seconds=round(overlap,4),
                overlap_fraction=round(fraction,4), points_in_overlap=len(points), contact=contact,
                pre_contact_overlap=round(intersection(start,stop,a,min(contact,b)),4)
                    if contact and contact>a else None)


def build():
    blobs = verified_files()
    if sha(INPUT) != EXPECTED:
        raise ValueError("different Lifeguard candidate batch")
    reviews = read(DIR/"label_reviews.json")
    if set(reviews) != set(read(DIR/"labeled_by_claude.json")):
        raise ValueError("unknown assistance provenance")
    clips, _ = catalog()
    index = {c["snippet"]:c for group in clips.values() for c in group}
    hydro = {}
    for entry in map(json.loads,(DIR/"pool_footage.jsonl").read_text(encoding="utf8").splitlines()):
        key = youtube(entry["source_url"])
        if not key or entry["label"] == "unlabeled":
            continue
        if key in hydro:
            raise ValueError("ambiguous shared video")
        hydro[key] = entry
    rows = []
    for r in map(json.loads, INPUT.read_text().splitlines()):
        key = r["source"]
        if key != r["clip"][:11] or (key in hydro) != r["hydro_source_overlap"] or r["training"] or r["role"]:
            raise ValueError("inconsistent candidate")
        rows.append(align(r,index[r["clip"]],hydro.get(key),reviews))
    shared = [r for r in rows if "hydro_id" in r]
    overlap = [r for r in shared if r["status"] in {"drown_contained","drown_partial"}]
    keys = {r["source"] for r in overlap}
    seconds = sum(union_seconds((max(r["nominal_seconds"][0],r["event"][0]),
                                 min(r["nominal_seconds"][1],r["event"][1]))
                                for r in overlap if r["source"] == key) for key in keys)
    stats = dict(runs=len(rows), ids=len({r["source"] for r in rows}), shared_runs=len(shared),
                 shared_ids=len({r["source"] for r in shared}), statuses=Counter(r["status"] for r in rows),
                 drown_overlap_runs=len(overlap), drown_overlap_ids=len(keys),
                 drown_overlap_unique_seconds=round(seconds,4),
                 with_point_in_overlap=sum(r["points_in_overlap"]>0 for r in overlap),
                 assisted_overlapping_runs=sum(r["assisted"] for r in overlap),
                 review_overlapping_runs=Counter(r["review"] or "unlisted" for r in overlap),
                 archive=DIGEST, intervals=EXPECTED, hydro_revision=REV, blobs=blobs, code=sha(Path(__file__)),
                 training_frames=0, blind_events=0, weak_frames=0,
                 disposition="metadata_only_unverified_rights_clock_and_target",
                 note="Nominal 30 Hz XML half-open times. Hydro README cites Lifeguard onset labels in evaluation. Shared uploads are not independent; point times are not spatial matches. No file-level media authorization, verified actor, or guaranteed negatives.")
    return rows, stats


if __name__ == "__main__":
    rows, stats = build()
    OUT.mkdir(exist_ok=True)
    (OUT/"intervals.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
    (OUT/"summary.json").write_text(json.dumps(stats,indent=2), encoding="utf8")
    print(json.dumps(stats).split('"archive"')[0])
