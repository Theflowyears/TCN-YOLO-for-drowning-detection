"""Acquire publisher-identified rescue clips into quarantine. No behavior labels."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import json
import shutil

from v3_sources import ROOT, OUT, dump
from v3_sources_dvids import fetch, segment, media, previous_ids
from v3_split import protected, canonical
from v3_dvids_overlap import sample, overlaps, CACHE

DEST = OUT / "reset_public"
ROWS = [
    {
        "url": "https://www.dvidshub.net/video/81932/coast-guard-rescues-father-and-son-surf-near-pacific-city-ore",
        "rights": True,
        "terms": "https://www.dvidshub.net/about/copyright",
        "date": "03.27.2010",
        "filename": "DOD_100066932",
        "virin": "100326-G-6562L-001",
        "length": "00:01:06",
        "taken": "03.27.2010",
        "location": "ASTORIA, OREGON, US"
    },
    {
        "url": "https://www.dvidshub.net/video/481733/coast-guard-rescues-surfer-distress-near-fire-island-new-york",
        "rights": True,
        "terms": "https://www.dvidshub.net/about/copyright",
        "date": "09.03.2016",
        "filename": "DOD_103632839",
        "virin": "160903-G-KU792-486",
        "length": "00:00:11",
        "taken": "09.03.2016",
        "location": "US"
    },
    {
        "url": "https://www.dvidshub.net/video/538297/coast-guard-rescues-2-adults-1-child-capsized-boat-near-menlo-park",
        "rights": True,
        "terms": "https://www.dvidshub.net/about/copyright",
        "date": "07.16.2017",
        "filename": "DOD_104595163",
        "virin": "170715-G-LS785-1001",
        "length": "00:00:26",
        "taken": "07.15.2017",
        "location": "SAN FRANCISCO, CALIFORNIA, US"
    },
    {
        "url": "https://www.dvidshub.net/video/754968/coast-guard-rescues-stranded-individual-marshalls-beach",
        "rights": True,
        "terms": "https://www.dvidshub.net/about/copyright",
        "date": "06.04.2020",
        "filename": "DOD_107840915",
        "virin": "200604-G-G0211-1001",
        "length": "00:01:24",
        "taken": "06.03.2020",
        "location": "SAN FRANCISCO, CALIFORNIA, US"
    },
    {
        "url": "https://www.dvidshub.net/video/764404/coast-guard-rescues-surfer-cape-falcon-ore",
        "rights": True,
        "terms": "https://www.dvidshub.net/about/copyright",
        "date": "08.23.2020",
        "filename": "DOD_107956133",
        "virin": "200822-G-SG988-9015",
        "length": "00:02:00",
        "taken": "08.22.2020",
        "location": "ARCH CAPE, OREGON, US"
    },
    {
        "url": "https://www.dvidshub.net/video/821820/coast-guard-rescues-2-persons-distress-just-off-condado-area-beach-san-juan-puerto-rico",
        "rights": True,
        "terms": "https://www.dvidshub.net/about/copyright",
        "date": "12.06.2021",
        "filename": "DOD_108684673",
        "virin": "211115-G-G0107-001",
        "length": "00:00:51",
        "taken": "11.14.2021",
        "location": "PR"
    },
    {
        "url": "https://www.dvidshub.net/video/964430/coast-guard-search-and-rescue-demonstration",
        "rights": True,
        "terms": "https://www.dvidshub.net/about/copyright",
        "date": "05.28.2025",
        "filename": "DOD_111028559",
        "virin": "250526-G-AG273-6151",
        "length": "00:00:32",
        "taken": "05.26.2025",
        "location": "SAN PEDRO, CALIFORNIA, US"
    },
    {
        "url": "https://www.dvidshub.net/video/1028601/coast-guard-air-station-savannah-rescues-stranded-kayaker",
        "rights": True,
        "terms": "https://www.dvidshub.net/about/copyright",
        "date": "11.04.2026",
        "filename": "DOD_112121341",
        "virin": "260914-G-G0107-1001",
        "length": "00:00:19",
        "taken": "09.14.2026",
        "location": "GEORGIA, US"
    }
]


def main():
    DEST.mkdir(exist_ok=True)
    groups, hashes, ids = protected()
    ids = set(ids) | previous_ids(ROOT / 'data/external')
    for path in OUT.rglob('*.mp4'):
        if DEST not in path.parents:
            ids.add(path.stem.split('.')[0])
    frames = {}
    for path in CACHE.glob('*.json'):
        if len(path.stem) == 64:
            frames[path.stem] = json.loads(path.read_text())['frames']
    previous = len(frames)
    report = []
    new = set()
    prior = DEST / "manifest.json"
    blocked = {x["url"]: x for x in json.loads(prior.read_text()) if x["status"] == "blocked"} if prior.exists() else {}
    hashes.update(json.loads(x)["sha"] for x in (OUT.parent/"registry/sources.jsonl").read_text().splitlines())
    for row in sorted(ROWS, key=lambda x: x["length"]):
        if row["url"] in blocked and "404 Client" in blocked[row["url"]]["error"]:
            report.append(blocked[row["url"]])
            continue
        uid = row['url'].split('/')[4]
        try:
            if uid in ids or canonical('dvids:' + uid) in groups:
                raise ValueError('prior ID or protected group')
            if not (DEST / (uid + '.json')).exists():
                _, size, _ = segment(media(row), 0, 99)
                used = sum(p.stat().st_size for p in DEST.iterdir())
                if used + size > (2000 << 20) or shutil.disk_usage(DEST).free < (25 << 30) + size:
                    raise ValueError('budget')
            with ThreadPoolExecutor(6) as pool:
                def chunked(url, start, stop, total=None, tag=None):
                    if total is None:
                        return segment(url, start, stop)
                    stride = 512 << 10
                    def chunk(i):
                        return segment(url, i, min(i+stride-1, stop), total, tag)[0]
                    return b"".join(pool.map(chunk, range(start, stop+1, stride))), total, tag
                with patch("v3_sources_dvids.segment", chunked):
                    item = fetch(row, DEST)
            if item['sha256'] in hashes or item['sha256'] in frames:
                raise ValueError('prior or protected hash')
            frames[item['sha256']] = list(sample(ROOT / item['path']))
            new.add(item['sha256'])
        except (ValueError, OSError) as exc:
            item = dict(**row, status='blocked', error=str(exc)[:180])
        print(uid, item.get('frames', item.get('error')), flush=True)
        report.append(item)
        dump(DEST / 'manifest.json', report)
    hits = [h for h in overlaps(frames) if h['uid'] in new]
    clips = [x for x in report if x['status'] == 'pending_review']
    summary = dict(previous_fingerprints=previous, matches=hits, unique_candidates=len(new),
                   note='Sampled dHash only. Session overlap unresolved. No person-level roles or event intervals.',
                   supervised=0, ssl=0, blind=0,
                   **{k:sum(x[k] for x in clips) for k in ('bytes','frames','seconds')})
    dump(DEST / 'report.json', summary)
    print(summary)


if __name__ == '__main__':
    main()

