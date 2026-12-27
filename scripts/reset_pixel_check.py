"""Second-pass comparison of historical detector dHash quarantine, without approvals."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import math

import cv2
import numpy as np

from reset_detector import OUT as AUDIT, references, sha, fingerprint, band_keys

OUT = AUDIT.parent / "reset_pixel_check"


def decode(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("changed image " + str(path))
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("decode failed " + str(path))
    return img


def compare_pixels(a, b):
    if a.shape != b.shape:
        raise ValueError("compare at native size")
    rmse = cv2.norm(a, b, cv2.NORM_L2) / math.sqrt(a.size)
    if not rmse:
        return dict(category="pixel_identical", mae=0, psnr_db=None)
    mae = cv2.norm(a, b, cv2.NORM_L1) / a.size
    psnr = 20 * math.log10(255 / rmse)
    return dict(category="possible_reencode" if psnr >= 35 and mae <= 3 else "weak_similarity",
                mae=round(mae, 5), psnr_db=round(psnr, 5))


def candidates(matrix, targets):
    index = defaultdict(list)
    for i, (_, _, _, bits) in enumerate(matrix):
        for key in band_keys(bits):
            index[key].append(i)
    for i in sorted(targets):
        bits = matrix[i][3]
        for j in sorted({j for k in band_keys(bits) for j in index[k]}):
            if i == j or (j in targets and j < i):
                continue
            distance = (bits ^ matrix[j][3]).bit_count()
            if distance <= 4:
                yield i, j, distance


def main():
    cv2.setNumThreads(1)
    source = AUDIT / "audit.jsonl"
    expected = json.loads((AUDIT / "summary.json").read_text())["manifests"]["audit"]
    if sha(source) != expected:
        raise ValueError("changed first pass")
    train = [json.loads(x) for x in source.read_text(encoding="utf8").splitlines()]
    targets = {i for i, r in enumerate(train) if r["disposition"] == "isolate_similarity"}
    items = [("train", Path(r["path"])) for r in train] + list(references())
    with ThreadPoolExecutor(4) as pool:
        matrix = [(k, p, h, dh) for (k, p), (h, dh) in
                  zip(items, pool.map(fingerprint, (p for _, p in items)))]
        if any(matrix[i][2] != r["sha256"] for i, r in enumerate(train)):
            raise ValueError("changed training set")
        pairs = list(candidates(matrix, targets))
        used = sorted({idx for i,j,_ in pairs for idx in (i,j)})
        print(len(targets), len(pairs), len(used), flush=True)
        def features(i):
            _, path, digest, _ = matrix[i]
            frame = decode(path, digest)
            return frame.shape, hashlib.sha256(frame).hexdigest(), cv2.resize(
                frame, (64,64), interpolation=cv2.INTER_AREA)
        meta = dict(zip(used, pool.map(features, used)))

    strongest = defaultdict(dict)
    counts = Counter()
    levels = {"weak_similarity": 1, "possible_reencode": 2, "pixel_identical": 3}
    def assign(i, j, result):
        if i not in targets:
            return
        group, path, digest, _ = matrix[j]
        score = (levels[result["category"]], -result["thumb_rmse"])
        if group not in strongest[i] or score > strongest[i][group][0]:
            strongest[i][group] = (score, dict(**result, path=str(path), sha256=digest))

    for i,j,d in pairs:
        shape, pixels, small = meta[i]
        shape2, pixels2, small2 = meta[j]
        error = cv2.norm(small, small2, cv2.NORM_L2) / math.sqrt(small.size)
        result = dict(category="weak_similarity", method="thumbnail_only")
        if shape == shape2 and pixels == pixels2:
            result = dict(category="pixel_identical", method="native_pixel_sha256")
        elif shape == shape2 and error <= 6.5:
            result = dict(**compare_pixels(decode(*matrix[i][1:3]), decode(*matrix[j][1:3])),
                          method="native_difference")
        result.update(dhash_distance=d, thumb_rmse=round(error, 6))
        counts[result["category"]] += 1
        assign(i,j,result)
        assign(j,i,result)
    rows = []
    for i in sorted(targets):
        if set(strongest[i]) != {key.removesuffix("_near") for key in train[i]["nearest"]}:
            raise ValueError("reference groups changed " + str(matrix[i][1]))
        groups = {key:v for key, (_,v) in strongest[i].items()}
        category = max((v["category"] for v in groups.values()), key=levels.get)
        rows.append(dict(path=str(matrix[i][1]), sha256=matrix[i][2], shape=meta[i][0],
                         pixel_sha256=meta[i][1], category=category, strongest_by_split=groups,
                         disposition="isolate_similarity", approved=False))
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT/"audit.jsonl"
    dest.write_text("".join(json.dumps(row, sort_keys=True)+"\n" for row in rows), encoding="utf8")
    summary = dict(input_sha256=expected, output_sha256=sha(dest), opencv=cv2.__version__,
                   images=len(rows), unique_pairs=len(pairs), pair_results=counts,
                   strongest_per_image=Counter(r["category"] for r in rows),
                   strongest_against_nontrain=Counter(max(
                       (v["category"] for k,v in r["strongest_by_split"].items() if k!="train"),
                       key=levels.get, default="no_nontrain_candidate") for r in rows),
                   approved=0,
                   rule="All dHash <=4 pairs involving isolated training images. Equal size and SHA256 "
                        "of decoded OpenCV BGR8 pixels confirms identical model input. Other equal-size "
                        "pairs with 64x64 AREA RMSE <=6.5 are checked at native size. PSNR >=35 dB "
                        "and MAE <=3 indicates possible re-encoding, not identity. All others remain "
                        "weak dHash candidates including resized and cropped frames. No clearance.")
    (OUT/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
