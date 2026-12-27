"""Curate a clean, leak-free 36-40 video dual-domain cohort for Tier A/B supervised building.

Writes:
    outputs/experiments/dual_v3/supervised_v4/cohort.json

Strictly excludes:
  - All 48 blocked holdout/blind-candidate groups from load_blocked_groups()
  - All 19 historical diagnostic regression video SHA-256s from val_video_diagnostic.jsonl
  - Any synthetic swimxyz videos

Does NOT start training, unseal blind tests, or modify default weights.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.historical_holdouts import identity
from scripts.train_video_clip_head import load_blocked_groups

CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"
PT_DIR = ROOT / "outputs/experiments/dual_v3/pretraining"
OUT = ROOT / "outputs/experiments/dual_v3/supervised_v4"

# Keyword heuristics for bucketing existing DVIDS videos with pre-extracted .pt caches
NEG_KEYWORDS = (
    "triathlon", "ironman", "swim-relay", "swimming-event", "swim-comptetition",
    "swim-competition", "swim-pt", "swim-qual", "swim-event", "open-water-swim",
    "novice-instructional", "physical-fitness", "back-float", "swimming-test",
    "swim-prep", "lap-swim",
)
RESCUE_KEYWORDS = (
    "rescue", "swift-water", "swiftwater", "high-water", "cliff-rescue",
    "disabled-sailboat", "capsized", "mariner", "survivor", "tanker-crew",
    "fishing", "over-water", "water-survival", "sere-training", "cold-water",
    "surf-sands", "windsurf", "hoist", "confidence", "combat-water",
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def load_title_and_url(video_path: Path) -> tuple[str, str]:
    j = video_path.with_suffix(".json")
    if not j.is_file():
        return "", ""
    try:
        d = json.loads(j.read_text(encoding="utf-8"))
        url = str(d.get("url") or d.get("source") or "")
        title = str(d.get("title") or url)
        return title, url
    except Exception:
        return "", ""


def index_pt_caches() -> dict[str, str]:
    """Map video stem -> preferred pretraining .pt cache path relative to ROOT."""
    # Preference order: richer / cleaner caches first
    order = ["dvids_extra", "dvids_new", "rescue_next", "rescue_pool", "rescue_surf_medium", "rescue_surf", "mob"]
    found: dict[str, str] = {}
    for sub in order:
        d = PT_DIR / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.pt")):
            found.setdefault(p.stem, str(p.relative_to(ROOT).as_posix()))
    return found


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    blocked = load_blocked_groups()
    diag_shas = {
        r["video_sha256"]
        for r in read_jsonl(CAT / "val_video_diagnostic.jsonl")
        if r.get("video_sha256")
    }
    raw_vids = read_jsonl(CAT / "train_video_raw_inventory.jsonl")
    pt_map = index_pt_caches()

    rescue_pool: list[dict] = []
    normal_pool: list[dict] = []
    mob_pool: list[dict] = []

    skipped_blocked = 0
    skipped_diag = 0

    for v in raw_vids:
        sha = v["sha256"]
        if sha in diag_shas:
            skipped_diag += 1
            continue
        p = Path(v["path"])
        stem = p.stem
        pool = v["pool"]
        if "swimxyz" in pool.lower():
            continue
        canon_key = f"dvids:{stem}" if stem.isdigit() else f"{pool}:{stem}"
        canon_gid = identity(canon_key)
        if canon_gid in blocked or identity(stem) in blocked:
            skipped_blocked += 1
            continue
        pt_rel = pt_map.get(stem)
        if not pt_rel:
            continue
        title, url = load_title_and_url(p)
        low = (title + " " + url).lower()
        entry = {
            "stem": stem,
            "name": v["name"],
            "pool": pool,
            "sha256": sha,
            "path": v["path"],
            "bytes": v["bytes"],
            "pt_cache": pt_rel,
            "canonical_group": "mobdrone:official_training" if "mobdrone" in pool else f"dvids:{stem}" if stem.isdigit() else f"{pool}:{stem}",
            "title": title[:160],
            "url": url,
            "domain_hint": "aerial" if "mobdrone" in pool else "surface",
        }
        if "mobdrone" in pool:
            mob_pool.append(entry)
        elif any(k in low for k in NEG_KEYWORDS) and not ("rescues-" in low or "rescue-swimmer" in low and "fitness" not in low):
            normal_pool.append(entry)
        elif any(k in low for k in RESCUE_KEYWORDS):
            rescue_pool.append(entry)

    # Sort deterministically and select balanced 38-40 video cohort:
    # - 18 rescue/distress/survival videos (preferring smaller/faster-to-decode real rescues first, diverse pools)
    # - 12 normal swimming/competition/triathlon hard negatives
    # - 10 diverse-altitude MOBDrone aerial clips (20m, 30m, 40m, 50m, 60m)
    rescue_pool.sort(key=lambda r: (0 if r["pool"] in ("v3_acq:rescue_surf", "v3_acq:rescue_next") else 1, r["bytes"], r["stem"]))
    normal_pool.sort(key=lambda r: (r["bytes"], r["stem"]))

    # Select diverse altitudes for MOBDrone
    mob_by_alt: dict[str, list[dict]] = {}
    for m in sorted(mob_pool, key=lambda r: r["stem"]):
        alt = "other"
        for tag in ("20m", "30m", "40m", "50m", "60m"):
            if tag in m["stem"]:
                alt = tag
                break
        mob_by_alt.setdefault(alt, []).append(m)
    selected_mob: list[dict] = []
    for round_idx in range(5):
        for alt in ("20m", "30m", "40m", "50m", "60m", "other"):
            items = mob_by_alt.get(alt, [])
            if round_idx < len(items) and len(selected_mob) < 10:
                selected_mob.append(items[round_idx])

    cohort: list[dict] = []
    for r in rescue_pool[:18]:
        cohort.append({**r, "bucket": "rescue_distress_candidate"})
    for r in normal_pool[:12]:
        cohort.append({**r, "bucket": "normal_swimming_negative"})
    for r in selected_mob:
        cohort.append({**r, "bucket": "aerial_uav_negative"})

    # Hard leakage checks
    cohort_shas = {r["sha256"] for r in cohort}
    cohort_gids = {identity(r["canonical_group"]) for r in cohort}
    blocked_overlap = len(cohort_gids & blocked)
    regression_overlap = len(cohort_shas & diag_shas)
    assert blocked_overlap == 0, f"Blocked group overlap: {blocked_overlap}"
    assert regression_overlap == 0, f"Regression SHA overlap: {regression_overlap}"

    payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_videos": len(cohort),
        "by_bucket": dict(Counter(r["bucket"] for r in cohort)),
        "by_domain_hint": dict(Counter(r["domain_hint"] for r in cohort)),
        "unique_groups": len({r["canonical_group"] for r in cohort}),
        "skipped_blocked": skipped_blocked,
        "skipped_diagnostic_regression": skipped_diag,
        "blocked_overlap": blocked_overlap,
        "regression_overlap": regression_overlap,
        "available_pools": {
            "rescue_candidates_with_pt": len(rescue_pool),
            "normal_candidates_with_pt": len(normal_pool),
            "mobdrone_with_pt": len(mob_pool),
        },
        "videos": cohort,
    }
    (OUT / "cohort.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in payload.items() if k != "videos"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
