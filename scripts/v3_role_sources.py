"""Acquire publisher descriptions for the original DVIDS training candidates."""
from datetime import datetime,timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import time
import urllib.request

ROOT=Path('outputs/experiments/dual_v3')
DEST=ROOT/'acquisition/role_context'
REG=ROOT/'registry'


class Metadata(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields={}

    def handle_starttag(self,tag,attrs):
        if tag=='meta':
            pairs=dict(attrs)
            key=pairs.get('property','')
            if key in ('og:url','og:description','og:title','og:image'):
                self.fields[key[3:]]=pairs.get('content','')


def parse(data,number):
    parser=Metadata()
    parser.feed(data.decode('utf8'))
    fields=parser.fields
    if (f'/video/{number}/' not in fields.get('url','') or not fields.get('description')
            or not fields.get('title')):
        raise ValueError('missing or unrelated publisher metadata')
    return fields


def candidates():
    urls={}
    for line in (REG/'identity_trace.jsonl').read_text(encoding='utf8').splitlines():
        r=json.loads(line)
        m=re.fullmatch(r'https://www\.dvidshub\.net/video/([0-9]+)/[\w-]+/?',r['source'] or '')
        if m and r['batch']!='R05':
            number=m[1]
            if r['source_file']!=number+'.mp4' or urls.setdefault(number,r['source'])!=r['source']:
                raise ValueError('ambiguous publisher reference')
    return urls


def acquire():
    DEST.mkdir(parents=True,exist_ok=True)
    for number,url in sorted(candidates().items()):
        path=DEST/(number+'.json')
        if path.exists():
            if json.loads(path.read_text(encoding='utf8'))['request']!=url:
                raise ValueError('different publisher request')
            continue
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url,timeout=15) as response:
                    data=response.read(4_000_000)
                    fields=parse(data,number)
                info=dict(request=url,metadata=fields,sha256=hashlib.sha256(data).hexdigest(),
                          retrieved=datetime.now(timezone.utc).isoformat())
                with path.open('x',encoding='utf8') as fp:
                    json.dump(info,fp,ensure_ascii=False,indent=2)
                print(number,len(fields['description']),flush=True)
                break
            except (OSError,ValueError) as exc:
                print(number,str(exc),flush=True)
                if attempt<2:
                    time.sleep(2**attempt)


if __name__=='__main__':
    acquire()
