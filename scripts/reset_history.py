"""Reconcile the frozen V3 historical register with the two-scale and dense audits.
The action is for the next data collection pass. It never adopts an old class label.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path

from v3_role_gate import checked, review_queue
from v3_role_triage import REPORT, REG, TEACHER, sha, read

OUT = REG / "reset_history"
DENSE = TEACHER / "dense"


def unique(rows, key):
    result = {}
    for row in rows:
        if row[key] in result:
            raise ValueError(f"duplicate {key}: {row[key]}")
        result[row[key]] = row
    return result


def registry(name, key):
    with (REG / (name + ".jsonl")).open(encoding="utf8") as stream:
        return unique(map(json.loads, stream), key)


def route(original, state, role):
    if original == "proxy":
        return "discard_proxy_label"
    if role is None:
        return "recover_original_evidence"
    if role["crop_exclusion"] or state == "reject_fixture":
        return "exclude_crop"
    if state != "role_or_person_unconfirmed":
        return "rebuild_track"
    votes = {role["narrow"], role["wide"]}
    if "identity_conflict" in votes or "competing_people" in votes:
        return "resolve_person"
    if "role_conflict" in votes:
        return "resolve_role"
    if "weak_person_evidence" in votes:
        return "verify_person"
    return "verify_role"


def check_join(w, src, verdict, geom, frames):
    expected = (w["id"], w["track"], src)
    if any((r["window"], r["track"], r["source"]) != expected for r in (verdict, geom)):
        raise ValueError("window/track/source mismatch")
    if frames != geom["frame_ids"] or len(geom["mask"]) != len(frames):
        raise ValueError("misaligned times")
    if verdict["geometry"] != geom["reason"]:
        raise ValueError("inconsistent geometry")


def counts(rows):
    return dict(windows=len(rows), tracks=len({w["track"] for w in rows}),
                sources=len({w["source_sha256"] for w in rows}),
                unique_frames=len({(w["source_sha256"], f) for w in rows for f in w["frames"]}),
                actions=dict(Counter(w["action"] for w in rows)))


def build():
    report = checked()
    roles = unique(report["rows"], "track")
    queue = unique(review_queue(report)["rows"], "window")
    audit = read(DENSE / "disposition.json")
    for name in ("windows.jsonl", "frames.jsonl", "tracks.jsonl"):
        if sha(REG / name) != audit["inputs"][name]:
            raise ValueError("register changed, rebuild evidence before routing")
    verdicts = unique(audit["rows"], "window")
    geometries = unique(read(DENSE / "windows.json")["rows"], "window")
    tracks = registry("tracks", "id")
    traces = registry("identity_trace", "track")
    windows = registry("windows", "id")
    if set(tracks) != set(traces) or set(roles) != {i for i,t in tracks.items() if t["origin"]=="auto"}:
        raise ValueError("track coverage mismatch")
    if set(verdicts) != set(geometries) or set(verdicts) != {k for k,w in windows.items() if w["track"] in roles}:
        raise ValueError("automatic coverage mismatch")
    results = []
    by_track = defaultdict(list)
    for k, w in windows.items():
        tid = w["track"]
        t, trace = tracks[tid], traces[tid]
        src = t["source_sha256"]
        frames = json.loads(w["frame_ids"])
        if src != trace["source_sha256"] or not set(frames).issubset(trace["observed_original_frames"]):
            raise ValueError(f"untraced frames in {k}")
        role = roles.get(tid)
        verdict, geom = verdicts.get(k, {}), geometries.get(k, {})
        if role:
            check_join(w, src, verdict, geom, frames)
        state = verdict.get("state", "no_dense_audit")
        row = dict(window=k, track=tid, source_sha256=src, view=t["view"], frames=frames,
                   original=w["reason"], geometry=geom.get("reason"), mask=geom.get("mask"),
                   predicted_ids=geom.get("predicted_ids"), dense_state=state,
                   role_queue=k in queue, action=route(w["reason"], state, role),
                   behavior_label=None, eligible_for_training=False)
        results.append(row)
        by_track[tid].append(row)
    details = []
    for tid, t in tracks.items():
        trace, role = traces[tid], roles.get(tid, {})
        rows = by_track[tid]
        if sorted(trace["windows"]) != sorted(w["window"] for w in rows) or not rows:
            raise ValueError(f"incomplete track {tid}")
        details.append(dict(track=tid, source_sha256=t["source_sha256"], session=trace["session"],
                            view=t["view"], batch=t["batch"], proposed_only=t["proposed_role"],
                            license_hint=trace["license_hint"], note=trace["historical_note"],
                            overlap=trace["overlap_candidates"], narrow=role.get("narrow"),
                            wide=role.get("wide"), triage=role.get("reason"),
                            actions=dict(Counter(w["action"] for w in rows)),
                            windows=trace["windows"], eligible_for_training=False))
    pending = [r for r in results if r["role_queue"]]
    files = [REG / (n+".jsonl") for n in ("tracks","identity_trace","windows","frames")]
    files += [REPORT, DENSE / "windows.json", DENSE / "disposition.json"]
    summary = dict(scope="historical_only", eligible_frames=0, approved_weak_frames=0,
                   blind_events=0, totals=counts(results), role_queue=counts(pending),
                   queue_by_view={v:counts([w for w in pending if w["view"]==v]) for v in ("surface","aerial")},
                   batches={b:counts([w for w in results if tracks[w["track"]]["batch"]==b])
                            for b in sorted({t["batch"] for t in tracks.values()})},
                   inputs={str(p.as_posix()):sha(p) for p in files}, code=sha(Path(__file__)))
    return summary, details, results, pending


if __name__ == "__main__":
    summary, details, results, pending = build()
    OUT.mkdir(exist_ok=True)
    for name, rows in (("tracks",details), ("windows",results), ("role_queue",pending)):
        (OUT / (name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary["totals"], summary["role_queue"])
