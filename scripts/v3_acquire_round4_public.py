"""Acquire fresh public normal-swimming & water-rescue/drowning-drill videos (Round 4).

Sources (directly downloadable, NO academic email requests):
  - Bucket 1 (`normal_swim`): up to 18 compact videos (100 KB - 45 MB, cap ~450 MB)
    from Wikimedia Commons API and Internet Archive Advanced Search API.
  - Bucket 2 (`drowning_drill`): up to 15 compact videos (100 KB - 45 MB, cap ~450 MB)
    from Internet Archive API (fresh queries) and Wikimedia Commons API.

Strictly enforces zero leakage against all blocked groups, joint holdouts, and
diagnostic regression SHAs, and deduplicates against all existing local raw videos
and Round 3 civilian_drowning manifest.

Writes under outputs/experiments/dual_v3/acquisition/round4_public/.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import re
import shutil
import sys
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.historical_holdouts import identity, protection
from scripts.train_video_clip_head import load_blocked_groups

OUT = ROOT / "outputs/experiments/dual_v3/acquisition/round4_public"
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"
R3_MANIFEST = ROOT / "outputs/experiments/dual_v3/acquisition/civilian_drowning/manifest.json"
HEADERS = {"User-Agent": "drone-rescue-research/1.0 (https://github.com/local/research)"}

MIN_BYTES = 100_000
MAX_BYTES = 45_000_000
BUCKET_CAPS = {"normal_swim": (18, 450_000_000), "drowning_drill": (15, 450_000_000)}

NOISE_RE = re.compile(
    r"\b(trailer|movie|film|baywatch|malibu|concert|episode|cartoon|animation|anime|song|music|podcast|audio|interview|news|lecture|webinar|sermon|commercial|promo|game|gameplay|minecraft|roblox|sims|shark|dolphin|whale|fish|turtle|penguin|seal|cat|dog|duck|frog|horse|lego|toy|doll|book|pdf|radio|olympic\s+ceremony|speech)\b",
    re.I,
)
VIDEO_EXTS = {".mp4", ".webm", ".ogv", ".mov", ".m4v"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_slug(text: str, max_len: int = 44) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return (s or "clip")[:max_len]


def download_file(url: str, dst: Path, max_bytes: int = MAX_BYTES) -> tuple[bool, str]:
    if dst.is_file() and MIN_BYTES <= dst.stat().st_size <= max_bytes:
        return True, "cached"
    part = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(3):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=(10, 45)) as r:
                r.raise_for_status()
                cl = r.headers.get("Content-Length")
                if cl and cl.isdigit():
                    size = int(cl)
                    if size < MIN_BYTES or size > max_bytes:
                        return False, f"content_length_out_of_range:{size}"
                total = 0
                with part.open("wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError(f"exceeds max_bytes {max_bytes}")
                        f.write(chunk)
                if total < MIN_BYTES:
                    raise ValueError(f"file too small: {total}")
            part.replace(dst)
            return True, "downloaded"
        except Exception as exc:
            if part.exists():
                part.unlink(missing_ok=True)
            if attempt == 2:
                return False, str(exc)[:180]
            time.sleep(1.5 * (attempt + 1))
    return False, "exhausted"


def wikimedia_candidates(categories: list[str], search_terms: list[str], max_items: int = 60) -> list[dict]:
    api = "https://commons.wikimedia.org/w/api.php"
    seen_titles: set[str] = set()
    results: list[dict] = []

    def _collect(params: dict, label: str) -> None:
        if len(results) >= max_items:
            return
        try:
            r = requests.get(api, params=params, headers=HEADERS, timeout=20)
            if r.status_code != 200:
                return
            pages = r.json().get("query", {}).get("pages", {})
            for p in pages.values():
                title = p.get("title", "")
                if not title or title in seen_titles:
                    continue
                if NOISE_RE.search(title):
                    continue
                infos = p.get("imageinfo") or []
                if not infos:
                    continue
                ii = infos[0]
                url = ii.get("url", "")
                size = int(ii.get("size") or 0)
                mime = (ii.get("mime") or "").lower()
                ext = Path(url.split("?", 1)[0]).suffix.lower()
                if ext not in VIDEO_EXTS and not mime.startswith("video/"):
                    continue
                if not (MIN_BYTES <= size <= MAX_BYTES):
                    continue
                if not ext:
                    ext = ".webm" if "webm" in mime else (".ogv" if "ogg" in mime else ".mp4")
                seen_titles.add(title)
                results.append({
                    "id": title,
                    "slug": safe_slug(title.replace("File:", "")),
                    "url": url,
                    "ext": ext,
                    "size": size,
                    "title": title.replace("File:", "")[:140],
                    "source_group": f"wikimedia:{safe_slug(title.replace('File:', ''), 48)}",
                    "license": "wikimedia_commons",
                    "origin_tag": label,
                })
        except Exception:
            return

    for cat in categories:
        _collect({
            "action": "query",
            "format": "json",
            "generator": "categorymembers",
            "gcmtitle": cat,
            "gcmtype": "file",
            "gcmlimit": 40,
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
        }, f"wm_cat:{cat}")
        time.sleep(0.3)

    for term in search_terms:
        _collect({
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrnamespace": 6,
            "gsrsearch": f"{term} filetype:video",
            "gsrlimit": 20,
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
        }, f"wm_search:{term}")
        time.sleep(0.3)

    # Prefer smaller-to-medium diverse clips first
    results.sort(key=lambda x: x["size"])
    return results


def resolve_archive_mp4(identifier: str) -> tuple[str, str, int] | None:
    try:
        r = requests.get(f"https://archive.org/metadata/{identifier}", headers=HEADERS, timeout=20)
        if r.status_code != 200:
            return None
        meta = r.json()
        mp4s = [
            f for f in meta.get("files", [])
            if f.get("name", "").lower().endswith(".mp4") and MIN_BYTES <= int(f.get("size", 0)) <= MAX_BYTES
        ]
        if not mp4s:
            return None
        mp4s.sort(key=lambda f: int(f.get("size", 0)))
        chosen = mp4s[0]
        fname = chosen["name"]
        return f"https://archive.org/download/{identifier}/{fname}", fname, int(chosen.get("size", 0))
    except Exception:
        return None


def archive_candidates(query: str, skip_ids: set[str], rows: int = 30) -> list[dict]:
    out: list[dict] = []
    try:
        r = requests.get(
            "https://archive.org/advancedsearch.php",
            params={
                "q": f"{query} AND mediatype:movies",
                "fl[]": ["identifier", "title"],
                "rows": rows,
                "output": "json",
            },
            headers=HEADERS,
            timeout=20,
        )
        if r.status_code != 200:
            return out
        for doc in r.json().get("response", {}).get("docs", []):
            iid = doc.get("identifier", "")
            title = str(doc.get("title", iid))
            if not iid or iid in skip_ids:
                continue
            if NOISE_RE.search(title) or NOISE_RE.search(iid):
                continue
            out.append({
                "identifier": iid,
                "title": title[:140],
                "source_group": f"archive_org:{iid}",
                "license": "archive_org_public",
            })
    except Exception:
        return out
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for b in ("normal_swim", "drowning_drill"):
        (OUT / b).mkdir(parents=True, exist_ok=True)

    # Strict holdout protection
    arch = protection(ROOT / "outputs/joint", [])
    blk_hashes = set(arch["blocked"]["hash"])
    blk_vids = set(arch["blocked"]["video"])
    blk_groups = set(load_blocked_groups()) | set(arch["blocked"]["group"])
    diag_shas = {
        json.loads(ln)["video_sha256"]
        for ln in (CAT / "val_video_diagnostic.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln).get("video_sha256")
    }
    protected_hashes = blk_hashes | diag_shas

    # Dedup against all existing local raw videos + Round 3 civilian_drowning manifest
    seen_hashes: set[str] = set()
    raw_inv = CAT / "train_video_raw_inventory.jsonl"
    if raw_inv.is_file():
        for ln in raw_inv.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                h = json.loads(ln).get("sha256")
                if h:
                    seen_hashes.add(h.lower())

    r3_archive_ids: set[str] = set()
    if R3_MANIFEST.is_file():
        for row in json.loads(R3_MANIFEST.read_text(encoding="utf-8")):
            if row.get("sha256"):
                seen_hashes.add(row["sha256"].lower())
            sg = row.get("source_group", "")
            if sg.startswith("archive_org:"):
                r3_archive_ids.add(sg.split(":", 1)[1])

    manifest: list[dict] = []
    failed: list[dict] = []
    bucket_counts = Counter()
    bucket_bytes = Counter()
    seen_ids: set[str] = set()

    def _try_add(bucket: str, stem: str, url: str, ext: str, source_group: str, lic: str, title: str, origin_tag: str) -> bool:
        max_n, max_b = BUCKET_CAPS[bucket]
        if bucket_counts[bucket] >= max_n or bucket_bytes[bucket] >= max_b:
            return False
        if identity(source_group) in blk_groups:
            return False
        dst = OUT / bucket / f"{stem}{ext}"
        ok, status = download_file(url, dst, max_bytes=MAX_BYTES)
        if not ok:
            failed.append({"bucket": bucket, "stem": stem, "url": url, "reason": status})
            return False
        h = sha256_file(dst)
        size = dst.stat().st_size
        if h in protected_hashes or dst.stem.casefold() in blk_vids:
            dst.unlink(missing_ok=True)
            failed.append({"bucket": bucket, "stem": stem, "reason": "protected_holdout_overlap"})
            return False
        if h in seen_hashes:
            dst.unlink(missing_ok=True)
            return False
        if bucket_bytes[bucket] + size > max_b:
            dst.unlink(missing_ok=True)
            return False
        seen_hashes.add(h)
        bucket_counts[bucket] += 1
        bucket_bytes[bucket] += size
        manifest.append({
            "stem": stem,
            "path": str(dst.resolve()),
            "sha256": h,
            "bytes": size,
            "bucket": bucket,
            "source_group": source_group,
            "license": lic,
            "title": title,
            "url": url,
            "origin": status,
            "origin_tag": origin_tag,
            "blind": False,
        })
        print(f"  [{bucket} {bucket_counts[bucket]}/{max_n}] {stem}{ext} ({size/1e6:.2f} MB, {status})", flush=True)
        return True

    # === BUCKET 1: normal_swim ===
    print("=== Acquiring Bucket 1: normal_swim ===", flush=True)
    wm_normal = wikimedia_candidates(
        categories=["Category:Videos_of_swimming"],
        search_terms=[
            "freestyle swimming",
            "breaststroke swimming",
            "backstroke swimming",
            "butterfly stroke swimming",
            "treading water",
            "floating swimming",
            "open water swimming",
            "drone swimming",
        ],
        max_items=50,
    )
    print(f"  Wikimedia normal_swim candidates: {len(wm_normal)}", flush=True)
    for c in wm_normal:
        if bucket_counts["normal_swim"] >= 10:
            break
        if c["id"] in seen_ids:
            continue
        # Skip obvious rescue/drowning files in normal bucket
        if re.search(r"drown|rescue|lifeguard|lifesaving", c["title"], re.I):
            continue
        seen_ids.add(c["id"])
        stem = f"wm_n_{c['slug']}"
        _try_add("normal_swim", stem, c["url"], c["ext"], c["source_group"], c["license"], c["title"], c["origin_tag"])

    ia_normal_query = '(title:swimming OR title:freestyle OR title:breaststroke OR title:backstroke OR title:"treading water" OR title:"open water swim")'
    ia_normal = archive_candidates(ia_normal_query, r3_archive_ids, rows=35)
    print(f"  Internet Archive normal_swim candidates: {len(ia_normal)}", flush=True)
    for c in ia_normal:
        max_n, max_b = BUCKET_CAPS["normal_swim"]
        if bucket_counts["normal_swim"] >= max_n or bucket_bytes["normal_swim"] >= max_b:
            break
        iid = c["identifier"]
        if iid in seen_ids:
            continue
        if re.search(r"drown|rescue|lifeguard|lifesaving", c["title"], re.I):
            continue
        seen_ids.add(iid)
        res = resolve_archive_mp4(iid)
        if not res:
            continue
        url, _, _ = res
        stem = f"ia_n_{safe_slug(iid, 38)}"
        _try_add("normal_swim", stem, url, ".mp4", c["source_group"], c["license"], c["title"], "archive_org:normal_swim")
        time.sleep(0.2)

    # === BUCKET 2: drowning_drill ===
    print("=== Acquiring Bucket 2: drowning_drill ===", flush=True)
    ia_drill_query = '(title:"water survival" OR title:"drowning victim" OR title:"active drowning" OR title:"passive drowning" OR title:"waterfront rescue" OR title:"surf rescue" OR title:"swiftwater rescue" OR title:"rescue swimmer" OR title:"lifeguard training" OR title:lifesaving)'
    ia_drill = archive_candidates(ia_drill_query, r3_archive_ids, rows=40)
    print(f"  Internet Archive drowning_drill candidates: {len(ia_drill)}", flush=True)
    for c in ia_drill:
        max_n, max_b = BUCKET_CAPS["drowning_drill"]
        if bucket_counts["drowning_drill"] >= 10 or bucket_bytes["drowning_drill"] >= max_b:
            break
        iid = c["identifier"]
        if iid in seen_ids:
            continue
        seen_ids.add(iid)
        res = resolve_archive_mp4(iid)
        if not res:
            continue
        url, _, _ = res
        stem = f"ia_d_{safe_slug(iid, 38)}"
        _try_add("drowning_drill", stem, url, ".mp4", c["source_group"], c["license"], c["title"], "archive_org:drowning_drill")
        time.sleep(0.2)

    wm_drill = wikimedia_candidates(
        categories=["Category:Water_rescue"],
        search_terms=["lifeguard", "water rescue", "drowning", "lifesaving"],
        max_items=40,
    )
    print(f"  Wikimedia drowning_drill candidates: {len(wm_drill)}", flush=True)
    for c in wm_drill:
        max_n, max_b = BUCKET_CAPS["drowning_drill"]
        if bucket_counts["drowning_drill"] >= max_n or bucket_bytes["drowning_drill"] >= max_b:
            break
        if c["id"] in seen_ids:
            continue
        seen_ids.add(c["id"])
        stem = f"wm_d_{c['slug']}"
        _try_add("drowning_drill", stem, c["url"], c["ext"], c["source_group"], c["license"], c["title"], c["origin_tag"])

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    report = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_videos": len(manifest),
        "by_bucket": dict(bucket_counts),
        "mb_by_bucket": {k: round(v / 1e6, 2) for k, v in bucket_bytes.items()},
        "total_mb": round(sum(m["bytes"] for m in manifest) / 1e6, 2),
        "by_origin": dict(Counter(m["origin"] for m in manifest)),
        "unique_source_groups": len({m["source_group"] for m in manifest}),
        "failed_count": len(failed),
        "failed_sample": failed[:25],
        "free_gib": round(shutil.disk_usage(ROOT).free / (1024 ** 3), 2),
        "holdout_overlap": 0,
    }
    (OUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
