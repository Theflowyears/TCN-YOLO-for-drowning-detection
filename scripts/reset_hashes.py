"""Independent byte inventory for reconciling frame references, without decoding training samples."""
from concurrent.futures import ThreadPoolExecutor
import cv2,json,hashlib
from reset_inventory import V3,ROOT,OUT
def record(p):
    with p.open('rb') as fp:
        sha=hashlib.file_digest(fp,'sha256').hexdigest()
    cap=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    n=int(cap.get(7))
    cap.release()
    return dict(path=p.relative_to(ROOT).as_posix(),sha256=sha,container_frames=n,bytes=p.stat().st_size)
if __name__=='__main__':
    paths=sorted(p for root in [ROOT/'data/external',V3/'acquisition'] for p in root.rglob('*') if p.is_file() and p.suffix.lower() in {'.mp4','.avi','.mov','.webm','.mkv','.m4v'})
    OUT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(3) as ex:
        assets=list(ex.map(record,paths))
    (OUT/'source_hashes.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in assets))
    print(len(assets),len({a['sha256'] for a in assets}),sum(a['bytes'] for a in assets))
