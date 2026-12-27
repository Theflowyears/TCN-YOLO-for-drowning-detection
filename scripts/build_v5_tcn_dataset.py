"""Assemble the clean v5 TCN auto-track bundle combining high-res aerial tracks and poison-free surface negatives."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.historical_holdouts import protection
from scripts.triage_local_dvids import BLIND_CANDIDATES


def _load_tracks(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else data.get("tracks", [])


def _track_sig(tr: dict) -> tuple:
    anc = tr.get("anchors") or []
    t0 = round(float(anc[0][0]), 1) if anc else 0.0
    t1 = round(float(anc[-1][0]), 1) if anc else 0.0
    return (tr.get("group"), tr.get("sha256"), tr.get("view"), tr.get("label"), t0, t1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v1-tracks", type=Path, default=ROOT / "outputs/experiments/joint_1216/auto_tracks/auto_tracks.json")
    p.add_argument("--v2-tracks", type=Path, default=ROOT / "outputs/experiments/joint_1216/auto_tracks_v2/auto_tracks.json")
    p.add_argument("--aer80-tracks", type=Path, default=ROOT / "outputs/experiments/joint_1216/auto_tracks_aer80/auto_tracks.json")
    p.add_argument("--malta-surface", type=Path, default=None)
    p.add_argument("--min-rescuer-disp", type=float, default=0.0)
    p.add_argument("--out", type=Path, default=ROOT / "outputs/experiments/joint_1216/auto_tracks_v5/auto_tracks.json")
    args = p.parse_args()

    v1 = _load_tracks(args.v1_tracks)
    v2 = _load_tracks(args.v2_tracks)
    aer80 = _load_tracks(args.aer80_tracks) if args.aer80_tracks.exists() else []

    selected: list[dict] = []
    seen_sigs: set[tuple] = set()
    dropped = Counter()

    def add_track(tr: dict, tag: str) -> None:
        vid = Path(tr["path"]).stem.casefold()
        grp = str(tr.get("group") or "")
        if vid in BLIND_CANDIDATES or grp == "dvids:743305":
            dropped[f"blocked_{tag}"] += 1
            return
        if not tr.get("license") or tr.get("split") != "train":
            dropped[f"invalid_{tag}"] += 1
            return
        clean = dict(tr, reviewed=False, audit_tier="auto_high_conf")
        sig = _track_sig(clean)
        if sig in seen_sigs:
            dropped[f"dup_{tag}"] += 1
            return
        seen_sigs.add(sig)
        selected.append(clean)

    # 1. Surface positives from v2 (fixed passive-victim & hyphenated slugs, zero 743305)
    for tr in v2:
        if tr.get("view") == "surface" and tr.get("label") == 1:
            add_track(tr, "surf_pos_v2")

    # 2. Restored diverse surface negatives from v1 (excluding dvids:743305) + any extra v2 control_swim
    for tr in v1:
        if tr.get("view") == "surface" and tr.get("label") == 0:
            if args.min_rescuer_disp > 0 and tr.get("role") == "control_rescuer":
                sig = tr.get("signals", {})
                if float(sig.get("net_displacement_scales", 0.0)) < args.min_rescuer_disp or float(sig.get("raised_ratio", 0.0)) >= 0.10:
                    dropped["surf_neg_stationary_rescuer"] += 1
                    continue
            add_track(tr, "surf_neg_v1")
    for tr in v2:
        if tr.get("view") == "surface" and tr.get("label") == 0:
            if args.min_rescuer_disp > 0 and tr.get("role") == "control_rescuer":
                sig = tr.get("signals", {})
                if float(sig.get("net_displacement_scales", 0.0)) < args.min_rescuer_disp or float(sig.get("raised_ratio", 0.0)) >= 0.10:
                    dropped["surf_neg_stationary_rescuer_v2"] += 1
                    continue
            add_track(tr, "surf_neg_v2")
    if args.malta_surface is not None and args.malta_surface.exists():
        for tr in _load_tracks(args.malta_surface):
            add_track(tr, "malta_surface")

    # 3. Aerial tracks: prefer 768px 80%-mAP50 aer80 tracks; fallback to v2 for groups not in aer80 (e.g. malta)
    aer80_groups = {tr.get("group") for tr in aer80 if tr.get("view") == "aerial"}
    for tr in aer80:
        if tr.get("view") != "aerial":
            continue
        if (tr.get("group") == "dvids:964171"
                and tr.get("role") == "control_rescuer"
                and float(tr.get("signals", {}).get("flow_energy", 0.0)) >= 0.25):
            dropped["aer_964171_rotor_wash_rescuer"] += 1
            continue
        add_track(tr, "aer80")
    for tr in v2:
        if tr.get("view") == "aerial" and tr.get("group") not in aer80_groups:
            if (tr.get("group") == "dvids:964171"
                    and tr.get("role") == "control_rescuer"
                    and float(tr.get("signals", {}).get("flow_energy", 0.0)) >= 0.25):
                dropped["aer_v2_964171_rotor_wash_rescuer"] += 1
                continue
            add_track(tr, "aer_v2_fallback")

    hist = protection(ROOT / "outputs/joint", selected)
    if hist["missing"] or hist["excluded"]:
        raise ValueError(f"historical holdout overlap: {hist}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(selected, indent=2), encoding="utf-8")

    summary = Counter((tr["view"], tr["label"], tr["role"]) for tr in selected)
    print(f"Wrote {len(selected)} tracks to {args.out}")
    print("Dropped:", dict(dropped))
    for k, v in sorted(summary.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
