"""Public competition material. Do not infer health or danger from athlete identity."""
from unittest.mock import patch
import json
import reset_public as intake
DEST=intake.OUT/'behavior4'
ROWS=json.loads(r'''[
  {
    "url": "https://www.dvidshub.net/video/537126/dod-warrior-games-swim-comptetition",
    "rights": true,
    "date": "07.08.2017",
    "filename": "DOD_104571582",
    "virin": "170708-N-PK218-001",
    "length": "00:04:41",
    "taken": "07.08.2017",
    "location": "CHICAGO, ILLINOIS, US",
    "terms": "https://www.dvidshub.net/about/copyright",
    "target_role": null,
    "event_time": null,
    "behavior_scope": "competition or swim test context only, per-person action and event interval unknown"
  },
  {
    "url": "https://www.dvidshub.net/video/694180/wounded-warriors-compete-swimming",
    "rights": true,
    "date": "06.30.2019",
    "filename": "DOD_106971622",
    "virin": "190629-F-NA897-503",
    "length": "00:02:19",
    "taken": "06.29.2019",
    "location": "CLEARWATER, FLORIDA, US",
    "terms": "https://www.dvidshub.net/about/copyright",
    "target_role": null,
    "event_time": null,
    "behavior_scope": "competition or swim test context only, per-person action and event interval unknown"
  },
  {
    "url": "https://www.dvidshub.net/video/586577/air-force-wounded-warrior-trials-swimming-competition",
    "rights": true,
    "date": "02.26.2018",
    "filename": "DOD_105346304",
    "virin": "180225-F-KG924-913",
    "length": "00:02:42",
    "taken": "02.25.2018",
    "location": "LAS VEGAS, NEVADA, US",
    "terms": "https://www.dvidshub.net/about/copyright",
    "target_role": null,
    "event_time": null,
    "behavior_scope": "competition or swim test context only, per-person action and event interval unknown"
  },
  {
    "url": "https://www.dvidshub.net/video/1000742/german-armed-forces-proficiency-badge-swim-qual-cbsc26",
    "rights": true,
    "date": "03.24.2026",
    "filename": "DOD_111593185",
    "virin": "260313-A-YH571-3001",
    "length": "00:03:17",
    "taken": "03.23.2026",
    "location": "RADCLIFF, KENTUCKY, US",
    "terms": "https://www.dvidshub.net/about/copyright",
    "target_role": null,
    "event_time": null,
    "behavior_scope": "competition or swim test context only, per-person action and event interval unknown"
  },
  {
    "url": "https://www.dvidshub.net/video/919134/bwc-marquette-lake",
    "rights": true,
    "date": "04.14.2024",
    "filename": "DOD_110235031",
    "virin": "240412-Z-IK914-2896",
    "length": "00:02:52",
    "taken": "04.12.2024",
    "location": "FORT INDIANTOWN GAP, PENNSYLVANIA, US",
    "terms": "https://www.dvidshub.net/about/copyright",
    "target_role": null,
    "event_time": null,
    "behavior_scope": "competition or swim test context only, per-person action and event interval unknown"
  },
  {
    "url": "https://www.dvidshub.net/video/995306/b-roll-setaf-af-troops-perform-100-meter-swim-compete-german-military-distinction",
    "rights": true,
    "date": "02.06.2026",
    "filename": "DOD_111514254",
    "virin": "260203-A-KJ763-8186",
    "length": "00:01:20",
    "taken": "02.03.2026",
    "location": "VICENZA, IT",
    "terms": "https://www.dvidshub.net/about/copyright",
    "target_role": null,
    "event_time": null,
    "behavior_scope": "competition or swim test context only, per-person action and event interval unknown"
  },
  {
    "url": "https://www.dvidshub.net/video/612444/german-armed-forces-proficiency-badge-swim-event",
    "rights": true,
    "date": "07.10.2018",
    "filename": "DOD_105807831",
    "virin": "180709-A-WS466-388",
    "length": "00:06:07",
    "taken": "07.09.2018",
    "location": "CAMP ARIFJAN, KW",
    "terms": "https://www.dvidshub.net/about/copyright",
    "target_role": null,
    "event_time": null,
    "behavior_scope": "competition or swim test context only, per-person action and event interval unknown"
  }
]''')
def main():
    DEST.mkdir(exist_ok=True)
    intake.dump(DEST/'publisher_context.json',ROWS)
    intake.dump(DEST/'queue.json',dict(command='.venv/Scripts/python.exe -B scripts/reset_behavior4.py',
        max_bytes=2000<<20,minimum_disk_reserve=30<<30,
        evidence='DVIDS public domain, subject to terms on each record. No role/interval ground truth.',
        exclusions={'537132':'same Chicago session as 537126','694163':'same Clearwater session as 694180',
                    '606280':'swim results insufficient to assign time and person in video; license not confirmed',
                    '929329':'previous catalog','971748':'previous catalog','412674':'previous catalog',
                    '997743':'previous catalog','918418':'previous catalog','871696':'previous catalog'},
        use='Only candidates. No labels from athlete identity, physical characteristics or competition participation.'))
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
