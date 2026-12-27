"""Fetch licensed candidate material into quarantine. Never append to training lists."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import shutil
from time import sleep
from urllib.parse import quote
import zipfile

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/external/rescue_v2_candidates"


def fetch(url, headers=None, limit=32 << 20):
    for i in range(3):
        try:
            with requests.get(url, headers=headers, timeout=(10, 90), stream=True) as r:
                r.raise_for_status()
                if headers and (r.status_code != 206 or r.headers.get("Content-Range", "").split("/")[0]
                                != headers["Range"].replace("=", " ")):
                    raise OSError("unexpected range response")
                buf = bytearray()
                for part in r.iter_content(131072):
                    buf.extend(part)
                    if len(buf) > limit:
                        raise ValueError("response exceeds budget")
                return bytes(buf)
        except (requests.RequestException, OSError):
            if i == 2:
                raise
            sleep(2 ** i)


class RemoteZip(io.RawIOBase):
    def __init__(self, volumes, cache=None):
        self.cache=cache
        self.volumes = volumes
        self.size = sum(v[1] for v in volumes)
        self.pos = self.start = 0
        self.data = b""

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + off
        if self.pos < 0:
            raise OSError("negative offset")
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.pos+n)
        if end <= self.pos:
            return b""
        if not self.start <= self.pos < end <= self.start + len(self.data):
            lo = self.pos if end < self.size - 131072 else max(0, self.pos-1048576)
            hi = min(self.size, max(lo+4194304, end))
            chunks, offset = [], 0
            for url, size in self.volumes:
                a, b = max(0, lo-offset), min(size, hi-offset)
                def get_part(bounds):
                    j,k = bounds
                    key = hashlib.sha256(f"{url}:{size}:{j}:{k}".encode()).hexdigest()
                    part = self.cache/key if self.cache else None
                    if part and part.exists() and part.stat().st_size==k-j:
                        return part.read_bytes()
                    buf = fetch(url, {"Range": f"bytes={j}-{k-1}"})
                    if len(buf) != k-j:
                        raise OSError("short ZIP range")
                    if part:
                        if shutil.disk_usage(self.cache).free < 30<<30:
                            raise OSError("storage reserve reached")
                        part.write_bytes(buf)
                    return buf
                bounds=[(j,min(j+(512<<10),b)) for j in range(a,b,512<<10)]
                # Resume earlier 512 KiB pieces. Coalesce contiguous missing pieces
                # into at most 4 MiB per server request to reduce 503s on large archives.
                def cached(bound):
                    j,k=bound
                    key=hashlib.sha256(f"{url}:{size}:{j}:{k}".encode()).hexdigest()
                    part=self.cache/key if self.cache else None
                    return part and part.exists() and part.stat().st_size==k-j
                grouped=[]
                for bound in bounds:
                    if (grouped and not cached(bound) and not cached(grouped[-1])
                            and bound[1]-grouped[-1][0]<=4194304):
                        grouped[-1]=(grouped[-1][0],bound[1])
                    else:
                        grouped.append(bound)
                with ThreadPoolExecutor(2) as pool:
                    chunks.extend(pool.map(get_part,grouped))
                offset += size
            self.start, self.data = lo, b"".join(chunks)
        piece = self.data[self.pos-self.start:end-self.start]
        self.pos = end
        return piece


def save(folder, name, buf, info):
    dst = folder / name
    if shutil.disk_usage(folder).free < (30 << 30) + len(buf):
        raise OSError("storage reserve reached")
    if dst.suffix.lower() in (".jpg", ".png"):
        with Image.open(io.BytesIO(buf)) as image:
            image.verify()
    digest = hashlib.sha256(buf).hexdigest()
    if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
        raise ValueError("refuse to replace local file")
    if not dst.exists():
        dst.write_bytes(buf)
    sidecar=dst.with_name(dst.name+'.json')
    temporary=sidecar.with_suffix('.partial')
    temporary.write_text(json.dumps(dict(info, sha256=digest,
        file=name, status="unreviewed"), ensure_ascii=False), encoding="utf-8")
    temporary.replace(sidecar)


def zenodo(kind, count, volume):
    folder = OUT/kind/volume
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    for rid in (["7755621"] if kind == "buoys" else ["19882319", "19912136"]):
        meta = json.loads(fetch(f"https://zenodo.org/api/records/{rid}"))
        if meta["metadata"]["license"]["id"] != "cc-by-4.0":
            raise ValueError("license changed")
        for f in meta["files"]:
            if kind == "buoys" and f["key"] != volume+".zip":
                continue
            parts.append((f"https://zenodo.org/records/{rid}/files/"+quote(f["key"]), f["size"]))
    used = set()
    for fn in ("verified_downloads.json", "source.json"):
        j = json.loads((ROOT/"data/external/malta_swimming_sample"/fn).read_text())
        used.update(x["member"] for x in j.get("clips", j.get("samples", [])))
    cache = folder/"chunks"
    cache.mkdir(exist_ok=True)
    with zipfile.ZipFile(RemoteZip(parts,cache)) as z:
        names = z.namelist()
        (folder/"catalog.json").write_text(json.dumps(names))
        selected = [x for x in z.infolist() if
                    (kind == "buoys" and "images/train/" in x.filename.lower() and x.filename.lower().endswith(".jpg"))
                    or (kind == "malta" and x.filename.lower().endswith(".mp4") and "ABOVE" in x.filename.upper()
                        and x.filename not in used and x.file_size < 680 << 20)]
        selected.sort(key=lambda x: x.header_offset if kind == "buoys" else x.file_size)
        print(kind, len(selected), "candidates", flush=True)
        if not selected:
            raise ValueError("no eligible members")
        for x in selected[:count]:
            name = Path(x.filename).name
            if (folder/(name+".json")).exists():
                continue
            print("verifying",name,x.file_size,flush=True)
            if x.file_size > 680<<20:
                raise ValueError("unexpected member size")
            save(folder, name, z.read(x), dict(member=x.filename, crc=x.CRC, sources=parts,
                                             license="cc-by-4.0", purpose="background" if kind=="buoys" else "motion"))
            print(name, flush=True)


def sea(count):
    repo = "dronefreak/SeaDronesSee"
    info = json.loads(fetch("https://huggingface.co/api/datasets/"+repo))
    if info["cardData"]["license"] != "cc0-1.0":
        raise ValueError("license changed")
    base = f"https://huggingface.co/datasets/{repo}/resolve/{info['sha']}/"
    files = set(f["rfilename"] for f in info["siblings"])
    known = {f.stem for f in (ROOT.parent/"video/seadronessee/data/images").rglob("*.jpg")}
    todo = []
    for f in sorted(files):
        label = f.replace("/images/", "/labels/").replace(".jpg", ".txt")
        if (f.startswith("data/images/train/") and f.endswith(".jpg") and label in files
                and Path(f).stem not in known and Path(f).stem.isdigit()):
            todo.append((f, label))
    folder = OUT/"seadronessee"
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"data.yaml").write_bytes(fetch(base+"data/data.yaml"))
    def one(pair):
        f, label = pair
        name = Path(f).name
        if (folder/(name+".json")).exists():
            return True
        try:
            ann = fetch(base+label).decode()
            for line in ann.splitlines():
                c, *v = line.split()
                if int(c) not in range(5) or len(v) != 4 or not all(0<=float(t)<=1 for t in v):
                    raise ValueError("invalid label")
            save(folder, name, fetch(base+f), dict(url=base+f, label_url=base+label,
                                                   annotations=ann, license="cc0-1.0"))
            return True
        except (ValueError, OSError) as e:
            print(f, str(e)[:100], flush=True)
            return False
    with ThreadPoolExecutor(4) as pool:
        ok = sum(pool.map(one, todo[:count]))
    print("paired", ok, "requested", count)
    if ok != count:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["buoys","malta","seadronessee"])
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--volume", choices=[f"{n}m" for n in range(10,101,10)], default="30m")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("positive count required")
    if args.kind == "seadronessee":
        sea(args.count)
    else:
        zenodo(args.kind, args.count, args.volume)


