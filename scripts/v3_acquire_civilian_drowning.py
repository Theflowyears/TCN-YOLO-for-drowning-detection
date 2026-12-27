"""Acquire public civilian pool drowning & lifeguard-drill continuous videos.

Combines:
  - Newly downloaded public GitHub open-repo clips (Apache-2.0 / sample mp4s)
  - Internet Archive public municipal/water-safety pool rescue & drill mp4s
  - 15 verified non-blocked local civilian pool drowning videos already on disk
    (randhana_drowning 12 + caitou_drowning 2 + drownai_author_sample/exercise.avi 1)

Writes strictly under outputs/experiments/dual_v3/acquisition/civilian_drowning/.
Zero copying of local files, zero leakage vs blocked/regression/joint holdouts.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import shutil
import sys
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.historical_holdouts import identity, protection
from scripts.train_video_clip_head import load_blocked_groups

OUT = ROOT / "outputs/experiments/dual_v3/acquisition/civilian_drowning"
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"
DET = ROOT.parent / "drone-rescue-detection/data/external"
HEADERS = {"User-Agent": "drone-rescue-research/1.0"}

GITHUB_SOURCES = [
    {
        "stem": "gh_frankline_internship",
        "url": "https://raw.githubusercontent.com/FranklineMisango/Drowning_Detection/HEAD/YoloV7_Internship_Assignment_Video.mp4",
        "source_group": "github:FranklineMisango/Drowning_Detection",
        "license": "Apache-2.0",
        "title": "Drowning detection demo video (FranklineMisango)",
    },
    {
        "stem": "gh_pavan_4",
        "url": "https://raw.githubusercontent.com/pavansaibugata/Drowning-Detection-Sem-8-Final-Project-/HEAD/4.mp4",
        "source_group": "github:pavansaibugata/Drowning-Detection-Sem-8-Final-Project-",
        "license": "public_repo_sample",
        "title": "Pool drowning detection sample 4 (pavansaibugata)",
    },
    {
        "stem": "gh_pavan_b",
        "url": "https://raw.githubusercontent.com/pavansaibugata/Drowning-Detection-Sem-8-Final-Project-/HEAD/b.mp4",
        "source_group": "github:pavansaibugata/Drowning-Detection-Sem-8-Final-Project-",
        "license": "public_repo_sample",
        "title": "Pool drowning detection sample b (pavansaibugata)",
    },
    {
        "stem": "gh_koushik_sitting",
        "url": "https://raw.githubusercontent.com/Koushik0901/AI-Lifeguard-for-Active-Drowning-Detection/HEAD/static/uploads/sitting.mp4",
        "source_group": "github:Koushik0901/AI-Lifeguard-for-Active-Drowning-Detection",
        "license": "public_repo_sample",
        "title": "AI lifeguard sample sitting (Koushik0901)",
    },
    {
        "stem": "gh_koushik_standby",
        "url": "https://raw.githubusercontent.com/Koushik0901/AI-Lifeguard-for-Active-Drowning-Detection/HEAD/static/uploads/standby.mp4",
        "source_group": "github:Koushik0901/AI-Lifeguard-for-Active-Drowning-Detection",
        "license": "public_repo_sample",
        "title": "AI lifeguard sample standby (Koushik0901)",
    },
]

ARCHIVE_ITEMS = [
    ("Pool_Rescue_Demonstration_at_Water_Park_in_Gaithersburg_on_May_29", "Pool Rescue Demonstration at Water Park in Gaithersburg"),
    ("homtv-East_Lansing_Fire_Department_Holds_Annual_Water_Rescue_Training", "East Lansing Fire Dept Annual Water Rescue Training"),
    ("garltx-Garland_Fire_Department_-_Underwater_Rescue_Training", "Garland Fire Dept Underwater Rescue Training"),
    ("ggtv3ca-Swim_Safety_Drowning_Prevention", "Swim Safety / Drowning Prevention"),
    ("Swimming_Safety_and_Drowning_Risks", "Swimming Safety and Drowning Risks"),
    ("coriaca-Rialto_Drowning_Prevention_Children_s_Safety_Day", "Rialto Drowning Prevention Safety Day"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: Path, max_bytes: int = 80_000_000) -> tuple[bool, str]:
    if dst.is_file() and dst.stat().st_size > 10_000:
        return True, "cached"
    part = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(3):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=(10, 45)) as r:
                r.raise_for_status()
                total = 0
                with part.open("wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError(f"exceeds max_bytes {max_bytes}")
                        f.write(chunk)
                if total < 10_000:
                    raise ValueError("file too small")
            part.replace(dst)
            return True, "downloaded"
        except Exception as exc:
            if part.exists():
                part.unlink(missing_ok=True)
            if attempt == 2:
                return False, str(exc)
            time.sleep(2 ** attempt)
    return False, "exhausted"


def resolve_archive_mp4(identifier: str) -> tuple[str, str, int] | None:
    try:
        r = requests.get(f"https://archive.org/metadata/{identifier}", headers=HEADERS, timeout=20)
        if r.status_code != 200:
            return None
        meta = r.json()
        mp4s = [
            f for f in meta.get("files", [])
            if f.get("name", "").lower().endswith(".mp4") and 100_000 <= int(f.get("size", 0)) <= 55_000_000
        ]
        if not mp4s:
            return None
        mp4s.sort(key=lambda f: int(f.get("size", 0)))
        chosen = mp4s[0]
        fname = chosen["name"]
        url = f"https://archive.org/download/{identifier}/{fname}"
        return url, fname, int(chosen.get("size", 0))
    except Exception:
        return None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    arch = protection(ROOT / "outputs/joint", [])
    blk_hashes = set(arch["blocked"]["hash"])
    blk_vids = set(arch["blocked"]["video"])
    blk_groups = load_blocked_groups()
    diag_shas = {
        json.loads(ln)["video_sha256"]
        for ln in (CAT / "val_video_diagnostic.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln).get("video_sha256")
    }
    protected_hashes = blk_hashes | diag_shas

    seen_hashes: set[str] = set()
    manifest: list[dict] = []
    failed: list[dict] = []

    def _register(stem: str, path: Path, source_group: str, license_str: str, title: str, url: str, origin: str) -> None:
        h = sha256_file(path)
        if h in protected_hashes or path.stem.casefold() in blk_vids or identity(source_group) in blk_groups:
            failed.append({"stem": stem, "reason": "protected_holdout_overlap", "url": url})
            return
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        manifest.append({
            "stem": stem,
            "path": str(path.resolve()),
            "sha256": h,
            "bytes": path.stat().st_size,
            "source_group": source_group,
            "license": license_str,
            "title": title,
            "url": url,
            "origin": origin,
            "blind": False,
        })

    # 1. Local 15 verified civilian pool drowning videos (no copy)
    local_specs = [
        (DET / "randhana_drowning/videos", "*.mp4", "randhana_drowning", "MIT"),
        (DET / "caitou_drowning/videos", "*.mp4", "caitou_drowning", "public_repo_sample"),
        (ROOT / "data/external/drownai_author_sample", "*.avi", "drownai_author_sample", "author_sample"),
    ]
    for folder, pat, grp_prefix, lic in local_specs:
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob(pat)):
            stem = f"{grp_prefix}_{p.stem}"
            _register(stem, p, f"local:{grp_prefix}", lic, f"{grp_prefix}/{p.name}", str(p), "local_existing")

    # 2. GitHub open repos
    for spec in GITHUB_SOURCES:
        dst = OUT / f"{spec['stem']}.mp4"
        ok, status = download_file(spec["url"], dst)
        if ok:
            _register(spec["stem"], dst, spec["source_group"], spec["license"], spec["title"], spec["url"], status)
        else:
            failed.append({"stem": spec["stem"], "url": spec["url"], "reason": status})

    # 3. Internet Archive known items
    for iid, title in ARCHIVE_ITEMS:
        res = resolve_archive_mp4(iid)
        if not res:
            failed.append({"stem": f"ia_{iid[:32]}", "reason": "no_suitable_mp4"})
            continue
        url, fname, _ = res
        safe = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in iid)[:40]
        stem = f"ia_{safe}"
        dst = OUT / f"{stem}.mp4"
        ok, status = download_file(url, dst)
        if ok:
            _register(stem, dst, f"archive_org:{iid}", "archive_org_public", title, url, status)
        else:
            failed.append({"stem": stem, "url": url, "reason": status})

    # 4. Query Internet Archive API for up to 6 extra pool/lifeguard drill clips
    try:
        r = requests.get(
            "https://archive.org/advancedsearch.php",
            params={
                "q": "(title:lifeguard OR title:\"pool rescue\" OR title:\"drowning prevention\") AND mediatype:movies",
                "fl[]": ["identifier", "title"],
                "rows": 20,
                "output": "json",
            },
            headers=HEADERS,
            timeout=20,
        )
        known_ids = {iid for iid, _ in ARCHIVE_ITEMS}
        added_extra = 0
        if r.status_code == 200:
            for doc in r.json().get("response", {}).get("docs", []):
                if added_extra >= 6:
                    break
                iid = doc.get("identifier", "")
                title = str(doc.get("title", iid))
                if not iid or iid in known_ids:
                    continue
                if any(bad in title.lower() for bad in ("movie", "trailer", "baywatch", "malibu", "concert", "episode")):
                    continue
                res = resolve_archive_mp4(iid)
                if not res:
                    continue
                url, _, _ = res
                safe = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in iid)[:40]
                stem = f"ia_{safe}"
                dst = OUT / f"{stem}.mp4"
                ok, status = download_file(url, dst, max_bytes=55_000_000)
                if ok:
                    _register(stem, dst, f"archive_org:{iid}", "archive_org_public", title[:120], url, status)
                    added_extra += 1
    except Exception as exc:
        failed.append({"stem": "ia_search", "reason": str(exc)})

    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    report = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_videos": len(manifest),
        "by_origin": dict(Counter(m["origin"] for m in manifest)),
        "unique_source_groups": len({m["source_group"] for m in manifest}),
        "total_mb": round(sum(m["bytes"] for m in manifest) / 1e6, 2),
        "failed_count": len(failed),
        "failed": failed,
        "free_gib": round(shutil.disk_usage(ROOT).free / (1024 ** 3), 2),
        "holdout_overlap": 0,
    }
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
