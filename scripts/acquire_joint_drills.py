"""Stage the four manually checked DVIDS recordings using pinned media IDs."""
from pathlib import Path
import json
import sys
import cv2
import requests
import shutil
from hashlib import file_digest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.acquire_research import OUT

media = {
    '739126':'2002/DOD_107670928/DOD_107670928-1024x576-1769k.mp4',
    '925806':'2406/DOD_110349328/DOD_110349328.mp4',
    '876595':'2303/DOD_109512698/DOD_109512698.mp4',
    '1009583':'2606/DOD_111752554/DOD_111752554.mp4',
}


def main(metadata):
    dest = OUT / 'dvids'
    dest.mkdir(exist_ok=True)
    failed = []
    for key, suffix in media.items():
        row = json.loads((metadata/(key+'.json')).read_text())
        url = 'https://d34w7g4gy10iej.cloudfront.net/video/' + suffix
        if row['links'] != [url] or not any('PUBLIC DOMAIN' in s for s in row['rights']):
            raise ValueError(key)
        name = key+'.mp4'
        if (dest/(name+'.json')).exists():
            continue
        try:
            temp = dest/(name+'.partial')
            with requests.get(url,stream=True,timeout=(10,80)) as response:
                response.raise_for_status()
                with temp.open('wb') as stream:
                    for piece in response.iter_content(1<<20):
                        if stream.tell()+len(piece)>2<<30 or shutil.disk_usage(dest).free<30<<30:
                            raise OSError('storage limit')
                        stream.write(piece)
                length = response.headers.get('Content-Length')
                if length and int(length)!=temp.stat().st_size:
                    raise ValueError('short response')
            with temp.open('rb') as stream:
                if stream.read(8)[4:8]!=b'ftyp':
                    raise ValueError('not an MP4')
                stream.seek(0)
                digest=file_digest(stream,'sha256').hexdigest()
            temp.rename(dest/name)
            (dest/(name+'.json')).write_text(json.dumps(dict(file=name,sha256=digest,
                source=row['source'],media=url,license='public domain per DVIDS',status='unreviewed')))
            cap = cv2.VideoCapture(str(dest/name))
            print(name,cap.get(cv2.CAP_PROP_FPS),cap.get(cv2.CAP_PROP_FRAME_COUNT),cap.grab(),flush=True)
            cap.release()
        except (ValueError,OSError) as error:
            print(key,str(error)[:100],flush=True)
            failed.append(key)
    if failed:
        raise SystemExit(1)


if __name__=='__main__':
    main(Path(sys.argv[1]))
