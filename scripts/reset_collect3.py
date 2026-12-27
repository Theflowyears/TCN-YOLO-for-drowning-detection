"""Resumable DVIDS public footage intake. No role truth, no training."""
from unittest.mock import patch
import json
import reset_public as intake

DEST=intake.OUT/'reset_collect3'
ROWS=json.loads(r'''[
  {
    "url": "https://www.dvidshub.net/video/291532/coast-guard-rescue-swimmers-demonstrate-importance-life-jackets",
    "rights": true,
    "date": "05.24.2013",
    "filename": "DOD_100822986",
    "virin": "130524-G-HR856-001",
    "length": "00:02:51",
    "taken": "05.23.2013",
    "location": "SAN DIEGO, CALIFORNIA, US",
    "terms": "https://www.dvidshub.net/about/copyright"
  },
  {
    "url": "https://www.dvidshub.net/video/756873/coast-guard-rescues-10-people-water-traverse-city",
    "rights": true,
    "date": "06.19.2020",
    "filename": "DOD_107861438",
    "virin": "200619-G-G0109-1001",
    "length": "00:09:25",
    "taken": "06.19.2020",
    "location": "TRAVERSE CITY, MICHIGAN, US",
    "terms": "https://www.dvidshub.net/about/copyright"
  },
  {
    "url": "https://www.dvidshub.net/video/1005204/coast-guard-air-station-houston-rescues-woman-and-hoists-two-men",
    "rights": true,
    "date": "05.04.2026",
    "filename": "DOD_111676713",
    "virin": "260502-G-G0108-1001",
    "length": "00:00:25",
    "taken": "05.02.2026",
    "location": "TEXAS, US",
    "terms": "https://www.dvidshub.net/about/copyright"
  },
  {
    "url": "https://www.dvidshub.net/video/969502/coast-guard-rescues-5-capsized-vessel-near-freeport-texas",
    "rights": true,
    "date": "07.09.2025",
    "filename": "DOD_111138762",
    "virin": "250709-G-G0108-1001",
    "length": "00:00:20",
    "taken": "07.09.2025",
    "location": "HOUSTON, TEXAS, US",
    "terms": "https://www.dvidshub.net/about/copyright"
  },
  {
    "url": "https://www.dvidshub.net/video/510670/coast-guard-rescues-man-clinging-capsized-boat-nantucket-sound",
    "rights": true,
    "date": "02.21.2017",
    "filename": "DOD_104095978",
    "virin": "170221-G-G0101-1001",
    "length": "00:02:12",
    "taken": "02.21.2017",
    "location": "CAPE COD, MASSACHUSETTS, US",
    "terms": "https://www.dvidshub.net/about/copyright"
  },
  {
    "url": "https://www.dvidshub.net/video/582140/coast-guard-rescues-4-water-after-boat-capsizes-near-eastport-maine",
    "rights": true,
    "date": "01.30.2018",
    "filename": "DOD_105281105",
    "virin": "180130-G-G0101-1004",
    "length": "00:00:36",
    "taken": "01.30.2018",
    "location": "EASTPORT, MAINE, US",
    "terms": "https://www.dvidshub.net/about/copyright"
  },
  {
    "url": "https://www.dvidshub.net/video/721237/coast-guard-rescues-man-after-boat-capsizes-near-juneau",
    "rights": true,
    "date": "11.10.2019",
    "filename": "DOD_107426653",
    "virin": "191109-G-G0217-1001",
    "length": "00:00:54",
    "taken": "11.09.2019",
    "location": "ALASKA, US",
    "terms": "https://www.dvidshub.net/about/copyright"
  },
  {
    "url": "https://www.dvidshub.net/video/492404/coast-guard-partner-agencies-rescue-5-capsized-boat-off-carolina-beach-nc",
    "rights": true,
    "date": "11.12.2016",
    "filename": "DOD_103840913",
    "virin": "161112-G-DN496-001",
    "length": "00:00:52",
    "taken": "11.12.2016",
    "location": "CAROLINA BEACH, NORTH CAROLINA, US",
    "terms": "https://www.dvidshub.net/about/copyright"
  },
  {
    "url": "https://www.dvidshub.net/video/891254/coast-guard-rescues-2-capsized-boat-near-savannah",
    "rights": true,
    "date": "07.23.2023",
    "filename": "DOD_109782442",
    "virin": "230723-G-G0107-1001",
    "length": "00:01:26",
    "taken": "07.23.2023",
    "location": "SAVANNAH, GEORGIA, US",
    "terms": "https://www.dvidshub.net/about/copyright"
  },
  {
    "url": "https://www.dvidshub.net/video/995548/swim-test-training-builds-water-survival-readiness-panama",
    "rights": true,
    "date": "02.09.2026",
    "filename": "DOD_111517858",
    "virin": "260203-A-CM201-9671",
    "length": "00:01:49",
    "taken": "02.03.2026",
    "location": "PA",
    "terms": "https://www.dvidshub.net/about/copyright"
  },
  {
    "url": "https://www.dvidshub.net/video/954014/florida-army-national-guard-water-survival-best-warrior-2025",
    "rights": true,
    "date": "03.01.2025",
    "filename": "DOD_110838034",
    "virin": "250227-A-RK151-1790",
    "length": "00:02:56",
    "taken": "02.26.2025",
    "location": "STARKE, FLORIDA, US",
    "terms": "https://www.dvidshub.net/about/copyright"
  },
  {
    "url": "https://www.dvidshub.net/video/941503/rsap-swim",
    "rights": true,
    "date": "10.26.2024",
    "filename": "DOD_110648003",
    "virin": "241025-Z-IK914-5692",
    "length": "00:01:22",
    "taken": "10.25.2024",
    "location": "FORT INDIANTOWN GAP, PENNSYLVANIA, US",
    "terms": "https://www.dvidshub.net/about/copyright"
  }
]''')

def main():
    DEST.mkdir(exist_ok=True)
    intake.dump(DEST/'publisher_context.json',ROWS)
    intake.dump(DEST/'queue.json',dict(command='.venv/Scripts/python.exe -B scripts/reset_collect3.py',
        pending_if_absent_from_manifest=True,max_bytes=2000<<20,minimum_disk_reserve=30<<30,
        evidence='Each DVIDS item checked for public domain listing, Video ID, VIRIN, date and filename. Subject to DVIDS restrictions.',
        use='Only candidates. No publisher person IDs or event intervals. Do not infer roles from titles.'))
    original=intake.protected
    def protected():
        groups,hashes,ids=original()
        for manifest in intake.OUT.glob('*/manifest.json'):
            if manifest.parent==DEST:continue
            for row in json.loads(manifest.read_text(encoding='utf-8-sig')):
                if isinstance(row,dict) and row.get('sha256'):
                    hashes.add(row['sha256'])
        return groups,hashes,ids
    with patch.object(intake,'DEST',DEST),patch.object(intake,'ROWS',ROWS),patch.object(intake,'protected',protected):
        intake.main()

if __name__=='__main__':main()
