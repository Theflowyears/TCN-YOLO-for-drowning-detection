"""Build the de-poisoned, leak-free v5 dual-domain person detection dataset."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import zipfile

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DET_DATA_ROOT = ROOT.parent / "drone-rescue-detection" / "data"


def source_key(stem: str) -> str:
    s = stem.lower()
    s = re.sub(r"__[0-9a-f]+_\d+$", "", s)
    s = s.split("_jpg.rf.")[0].split("_png.rf.")[0].split(".rf.")[0]
    s = s.strip("-_ ")
    s = re.sub(r"[-_](mp4|mov|avi|png|jpg)[-_]\d+$", "", s)
    s = re.sub(r"[-_]\d+$", "", s)
    return s.strip("-_ ")


def dhash64_array(img: np.ndarray) -> int:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (resized[:, 1:] > resized[:, :-1]).flatten()
    val = 0
    for bit in bits:
        val = (val << 1) | int(bool(bit))
    return val


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def clean_and_clip_yolo(label_text: str) -> tuple[str, int, int]:
    """Map all classes -> 0, clip boxes to [0, 1], and drop degenerate boxes."""
    kept = []
    clipped = 0
    dropped = 0
    for line in label_text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = map(float, parts[1:5])
        x1, y1 = cx - bw / 2.0, cy - bh / 2.0
        x2, y2 = cx + bw / 2.0, cy + bh / 2.0
        cx1, cy1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
        cx2, cy2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            clipped += 1
        nw, nh = cx2 - cx1, cy2 - cy1
        if nw <= 0.002 or nh <= 0.002:
            dropped += 1
            continue
        ncx, ncy = 0.5 * (cx1 + cx2), 0.5 * (cy1 + cy2)
        kept.append(f"0 {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
    return ("\n".join(kept) + "\n" if kept else ""), clipped, dropped


def collect_forbidden_index(aerial_val_txt: Path) -> dict:
    forb_dirs = [
        DET_DATA_ROOT / "canonical" / "images" / "val_clean",
        DET_DATA_ROOT / "canonical" / "images" / "test_clean",
        DET_DATA_ROOT / "canonical" / "images" / "val_local",
        DET_DATA_ROOT / "canonical" / "images" / "test_local",
    ]
    hashes: set[str] = set()
    stems: set[str] = set()
    keys: set[str] = set()
    dhashes: list[int] = []
    seen_paths: list[Path] = []
    for folder in forb_dirs:
        if folder.exists():
            seen_paths.extend(
                sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            )
    for line in aerial_val_txt.read_text(encoding="utf-8").splitlines():
        p = Path(line.strip())
        if p.exists():
            seen_paths.append(p)
    for p in seen_paths:
        raw = p.read_bytes()
        hashes.add(sha256_bytes(raw))
        stems.add(p.stem)
        sk = source_key(p.stem)
        if sk:
            keys.add(sk)
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            dhashes.append(dhash64_array(img))
    return dict(hashes=hashes, stems=stems, keys=keys, dhashes=dhashes, count=len(seen_paths))


def check_clean(raw: bytes, stem: str, forb: dict, *, check_key: bool = False, dhash_thresh: int = 6) -> tuple[bool, int | None, str | None]:
    if "DJI_0804" in stem or stem in forb["stems"]:
        return False, None, "stem"
    if check_key:
        sk = source_key(stem)
        if not sk or sk in forb["keys"]:
            return False, None, "source_key"
    if sha256_bytes(raw) in forb["hashes"]:
        return False, None, "sha256"
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return False, None, "decode"
    dh = dhash64_array(img)
    if any((dh ^ fh).bit_count() <= dhash_thresh for fh in forb["dhashes"]):
        return False, None, "dhash"
    return True, dh, None


def stage_uddd_zip(zip_path: Path, out_root: Path, forb: dict, *, stride: int = 12) -> tuple[list[str], Counter]:
    stats = Counter()
    kept_paths: list[str] = []
    dst_img_dir = out_root / "ext_uddd_v2" / "images"
    dst_lbl_dir = out_root / "ext_uddd_v2" / "labels"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        train_imgs = sorted(
            n for n in zf.namelist()
            if n.startswith("datasets/images/train/") and n.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        for n in train_imgs[::max(1, stride)]:
            stem = Path(n).stem
            lbl_name = f"datasets/labels/train/{stem}.txt"
            if lbl_name not in zf.namelist():
                stats["missing_label"] += 1
                continue
            raw = zf.read(n)
            ok, _, reason = check_clean(raw, stem, forb)
            if not ok:
                stats[f"dropped_{reason}"] += 1
                continue
            clipped_txt, clp, drp = clean_and_clip_yolo(zf.read(lbl_name).decode("utf-8", errors="ignore"))
            if not clipped_txt:
                stats["dropped_empty_after_clip"] += 1
                continue
            stats["clipped_boxes"] += clp
            stats["dropped_boxes"] += drp
            dst_im = dst_img_dir / f"uddd_{Path(n).name}"
            dst_lb = dst_lbl_dir / f"uddd_{stem}.txt"
            if not dst_im.exists():
                dst_im.write_bytes(raw)
            dst_lb.write_text(clipped_txt, encoding="utf-8")
            kept_paths.append(dst_im.resolve().as_posix())
            stats["kept"] += 1
    return kept_paths, stats


def stage_traindata2_extra(out_root: Path, forb: dict, existing_surface: list[str], *, max_extra: int = 600) -> tuple[list[str], Counter]:
    stats = Counter()
    kept_paths: list[str] = []
    td2_img = DET_DATA_ROOT / "raw/traindata2/images/train"
    td2_lbl = DET_DATA_ROOT / "raw/traindata2/labels/train"
    if not td2_img.exists():
        return kept_paths, stats
    # Build existing train_local key + dHash pool so we only add genuinely new frames
    existing_keys = {source_key(Path(p).stem) for p in existing_surface}
    existing_dhs: list[int] = []
    for p in existing_surface:
        if "train_local" in p:
            im = cv2.imread(p)
            if im is not None:
                existing_dhs.append(dhash64_array(im))

    dst_img_dir = out_root / "ext_td2_clean" / "images"
    dst_lbl_dir = out_root / "ext_td2_clean" / "labels"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    # Keep 1 candidate per unique Roboflow base stem
    by_base: dict[str, Path] = {}
    for p in sorted(td2_img.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        sk = source_key(p.stem)
        if not sk or sk in forb["keys"]:
            stats["dropped_forb_key"] += 1
            continue
        base = p.stem.split(".rf.")[0]
        by_base.setdefault(base, p)

    for base, p in sorted(by_base.items()):
        lbl = td2_lbl / f"{p.stem}.txt"
        if not lbl.exists():
            stats["missing_label"] += 1
            continue
        raw = p.read_bytes()
        ok, dh, reason = check_clean(raw, p.stem, forb, check_key=True)
        if not ok or dh is None:
            stats[f"dropped_{reason}"] += 1
            continue
        if any((dh ^ edh).bit_count() <= 4 for edh in existing_dhs):
            stats["dropped_intra_dup"] += 1
            continue
        clipped_txt, clp, drp = clean_and_clip_yolo(lbl.read_text(encoding="utf-8", errors="ignore"))
        if not clipped_txt:
            stats["dropped_empty_after_clip"] += 1
            continue
        stats["clipped_boxes"] += clp
        stats["dropped_boxes"] += drp
        existing_dhs.append(dh)
        dst_im = dst_img_dir / f"td2_{p.name}"
        dst_lb = dst_lbl_dir / f"td2_{p.stem}.txt"
        link_or_copy(p, dst_im)
        dst_lb.write_text(clipped_txt, encoding="utf-8")
        kept_paths.append(dst_im.resolve().as_posix())
        stats["kept"] += 1
        if len(kept_paths) >= max_extra:
            break
    return kept_paths, stats


def stage_afo(out_root: Path, forb: dict) -> tuple[list[str], Counter]:
    stats = Counter()
    kept_paths: list[str] = []
    src_img = ROOT / "data/external/afo_person_sample/images/train"
    src_lbl = ROOT / "data/external/afo_person_sample/labels/train"
    if not src_img.exists():
        return kept_paths, stats
    dst_img = out_root / "ext_afo_train" / "images"
    dst_lbl = out_root / "ext_afo_train" / "labels"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)
    for p in sorted(src_img.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        lbl = src_lbl / f"{p.stem}.txt"
        if not lbl.exists():
            continue
        raw = p.read_bytes()
        ok, _, reason = check_clean(raw, p.stem, forb)
        if not ok:
            stats[f"dropped_{reason}"] += 1
            continue
        clipped_txt, clp, drp = clean_and_clip_yolo(lbl.read_text(encoding="utf-8", errors="ignore"))
        stats["clipped_boxes"] += clp
        stats["dropped_boxes"] += drp
        dst_im = dst_img / p.name
        dst_lb = dst_lbl / f"{p.stem}.txt"
        link_or_copy(p, dst_im)
        dst_lb.write_text(clipped_txt, encoding="utf-8")
        kept_paths.append(dst_im.resolve().as_posix())
        stats["kept"] += 1
    return kept_paths, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection_v5")
    parser.add_argument("--v3-train", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection/train.txt")
    parser.add_argument("--surface-val", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection/surface_val.txt")
    parser.add_argument("--aerial-val", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection/aerial_val.txt")
    parser.add_argument("--uddd-stride", type=int, default=12)
    parser.add_argument("--max-images-train", type=int, default=450)
    parser.add_argument("--max-td2-extra", type=int, default=600)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    forb = collect_forbidden_index(args.aerial_val)
    print(f"Forbidden reference index: {forb['count']} images, {len(forb['keys'])} source keys")

    surface_paths: list[str] = []
    aerial_paths: list[str] = []
    images_train_pool: list[str] = []
    source_stats: dict[str, dict] = {}
    v3_by_src = Counter()

    for raw_p in args.v3_train.read_text(encoding="utf-8").splitlines():
        raw_p = raw_p.strip()
        if not raw_p:
            continue
        p = Path(raw_p)
        if not p.exists() or "DJI_0804" in p.name or p.stem in forb["stems"]:
            continue
        if sha256_bytes(p.read_bytes()) in forb["hashes"]:
            continue
        tag = f"{p.parent.parent.name}/{p.parent.name}"
        resolved = p.resolve().as_posix()
        if tag == "images/train":
            images_train_pool.append(resolved)
        elif any(k in tag for k in ("train_local", "train_ext", "mined_frames")):
            v3_by_src[tag] += 1
            surface_paths.append(resolved)
        else:
            v3_by_src[tag] += 1
            aerial_paths.append(resolved)

    # Stratified subsample from generic images/train so aerial doesn't overwhelm surface
    if args.max_images_train and len(images_train_pool) > args.max_images_train:
        step = len(images_train_pool) / args.max_images_train
        picked = [images_train_pool[int(i * step)] for i in range(args.max_images_train)]
    else:
        picked = images_train_pool
    aerial_paths.extend(picked)
    v3_by_src["images/train_subsampled"] = len(picked)
    for tag, cnt in sorted(v3_by_src.items()):
        source_stats[f"v3:{tag}"] = {"kept": cnt}

    td2_kept, td2_st = stage_traindata2_extra(args.out, forb, surface_paths, max_extra=args.max_td2_extra)
    surface_paths.extend(td2_kept)
    source_stats["ext_td2_clean"] = dict(td2_st)

    uddd_zip = ROOT / "data/external/uddd_v2/datasets.zip"
    if uddd_zip.exists():
        uddd_kept, uddd_st = stage_uddd_zip(uddd_zip, args.out, forb, stride=args.uddd_stride)
        surface_paths.extend(uddd_kept)
        source_stats["ext_uddd_v2"] = dict(uddd_st)

    afo_kept, afo_st = stage_afo(args.out, forb)
    aerial_paths.extend(afo_kept)
    source_stats["ext_afo_train"] = dict(afo_st)

    train_paths = []
    i = j = 0
    while i < len(surface_paths) or j < len(aerial_paths):
        if i < len(surface_paths):
            train_paths.append(surface_paths[i])
            i += 1
        if j < len(aerial_paths):
            train_paths.append(aerial_paths[j])
            j += 1

    surf_val = [Path(x.strip()).resolve().as_posix() for x in args.surface_val.read_text(encoding="utf-8").splitlines() if x.strip()]
    aer_val = [Path(x.strip()).resolve().as_posix() for x in args.aerial_val.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert not (set(train_paths) & (set(surf_val) | set(aer_val))), "Train/val path overlap!"

    train_txt = args.out / "train.txt"
    surf_txt = args.out / "surface_val.txt"
    aer_txt = args.out / "aerial_val.txt"
    train_txt.write_text("\n".join(train_paths) + "\n", encoding="utf-8")
    surf_txt.write_text("\n".join(surf_val) + "\n", encoding="utf-8")
    aer_txt.write_text("\n".join(aer_val) + "\n", encoding="utf-8")

    root_pos = args.out.resolve().as_posix()
    for yname, (names, val_file) in {
        "v5_surface_val.yaml": (["Person"], surf_txt),
        "v5_aerial_val.yaml": (["Person"], aer_txt),
        "v5_reviewer.yaml": (["person"], surf_txt),
    }.items():
        (args.out / yname).write_text(
            yaml.safe_dump({
                "path": root_pos,
                "train": train_txt.resolve().as_posix(),
                "val": val_file.resolve().as_posix(),
                "names": names,
            }),
            encoding="utf-8",
        )

    manifest = dict(
        surface_train=len(surface_paths),
        aerial_train=len(aerial_paths),
        total_train=len(train_paths),
        surface_val=len(surf_val),
        aerial_val=len(aer_val),
        sources=source_stats,
        leak_checks=dict(path_overlap=0, skpalu_included=False, ai_drone_duplicated=False,
                         forbidden_reference_size=forb["count"]),
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
