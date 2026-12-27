"""Acquire public US water rescue instruction into isolation. Re-run this file to resume."""
import json
from pathlib import Path
from unittest.mock import patch
import reset_public as intake

DEST=intake.OUT/'reset_collect2'
ROWS=[]
for url,date,taken,filename,virin,length,location,creator,context in [
 ('https://www.dvidshub.net/video/751454/reach-throw-row-dont-go-call-help','05.06.2020','05.06.2020','DOD_107804082','200506-A-WS123-004','00:02:09','US','Pamela Doty','Proctor Lake shore assistance instruction, presenter not a victim'),
 ('https://www.dvidshub.net/video/884115/b-roll-onslow-beach-emergency-response-training-exercise','05.22.2023','05.18.2023','DOD_109652223','230518-M-EY512-1001','00:03:06','CAMP LEJEUNE, NORTH CAROLINA, US','Joel Castaneda','Onslow Beach simulated emergency exercise, responders and trainees'),
 ('https://www.dvidshub.net/video/881812/mcwss-rescues','05.02.2023','04.03.2023','DOD_109610642','230403-M-QR623-1001','00:23:18','CAMP JOHNSON, NORTH CAROLINA, US','Sharon McPeak','Marine water survival school victim approach, escape, tow and carries')
]:
    ROWS.append(dict(url=url,date=date,taken=taken,filename=filename,virin=virin,length=length,
                     location=location,creator=creator,clip_context=context,rights=True,
                     terms='https://www.dvidshub.net/about/copyright',
                     copyright_notice='PUBLIC DOMAIN on publisher source page',
                     event_time=None,target_role=None))

def main():
    DEST.mkdir(exist_ok=True)
    intake.dump(DEST/'publisher_context.json',ROWS)
    intake.dump(DEST/'queue.json',dict(command='.venv/Scripts/python.exe -B scripts/reset_collect2.py',
        pending_if_absent_from_manifest=True,extra_candidate=dict(url='https://www.dvidshub.net/video/967622/usace-swf-hosts-multi-agency-water-rescue-training',
        bytes=575777101,reason='deferred to respect 2 GiB intake cap'),
        max_bytes=2000<<20,minimum_disk_reserve=30<<30,
        use='training material candidates only, no verified person-level behavior or event times'))
    with patch.object(intake,'DEST',DEST),patch.object(intake,'ROWS',ROWS):
        intake.main()
if __name__=='__main__':main()
