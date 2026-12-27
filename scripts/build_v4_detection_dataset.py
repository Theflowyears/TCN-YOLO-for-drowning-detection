"""Build a leak-free, domain-balanced v4 person detection dataset for dual-val YOLO training."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DET_DATA_ROOT = ROOT.parent / "drone-rescue-detection" / "data"


def dhash64_array(img: np.ndarray) -> int:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (resized[:, 1:] > resized[:, :-1]).flatten()
    val = 0
    for bit in bits:
        val = (val << 1) | int(bool(bit))
    return val


def dhash64_file(path: Path) -> int | None:
    img = cv2.imread(str(path))
    return dhash64_array(img) if img is not None else None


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


def collapse_yolo_to_person(label_text: str) -> str:
    kept = []
    for line in label_text.splitlines():
        parts = line.split()
        if len(parts) >= 5:
            kept.append("0 " + " ".join(parts[1:5]))
    return "\n".join(kept) + ("\n" if kept else "")


def label_path_for(img_path: Path) -> Path:
    text = str(img_path)
    if "\\images\\" in text:
        return Path(text.replace("\\images\\", "\\labels\\", 1)).with_suffix(".txt")
    if "/images/" in text:
        return Path(text.replace("/images/", "/labels/", 1)).with_suffix(".txt")
    return img_path.parent.parent / "labels" / f"{img_path.stem}.txt"


def collect_forbidden_index(aerial_val_txt: Path) -> dict:
    forb_dirs = [
        DET_DATA_ROOT / "canonical" / "images" / "val_clean",
        DET_DATA_ROOT / "canonical" / "images" / "test_clean",
        DET_DATA_ROOT / "canonical" / "images" / "val_local",
        DET_DATA_ROOT / "canonical" / "images" / "test_local",
    ]
    hashes: set[str] = set()
    stems: set[str] = set()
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
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            dhashes.append(dhash64_array(img))
    return dict(hashes=hashes, stems=stems, dhashes=dhashes, count=len(seen_paths))


def is_clean(raw: bytes, stem: str, forb: dict, *, dhash_thresh: int = 6) -> tuple[bool, str | None]:
    if "DJI_0804" in stem or stem in forb["stems"]:
        return False, "stem"
    if sha256_bytes(raw) in forb["hashes"]:
        return False, "sha256"
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return False, "decode"
    dh = dhash64_array(img)
    if any((dh ^ fh).bit_count() <= dhash_thresh for fh in forb["dhashes"]):
        return False, "dhash"
    return True, None


def stage_directory_source(
    name: str, src_img_dir: Path, src_lbl_dir: Path, out_root: Path, forb: dict, *, max_count: int | None = None
) -> tuple[list[str], Counter]:
    stats = Counter()
    kept_paths: list[str] = []
    dst_img_dir = out_root / name / "images"
    dst_lbl_dir = out_root / name / "labels"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(p for p in src_img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if max_count and len(imgs) > max_count:
        step = len(imgs) / max_count
        imgs = [imgs[int(i * step)] for i in range(max_count)]
    for p in imgs:
        lbl = src_lbl_dir / f"{p.stem}.txt"
        if not lbl.exists():
            stats["missing_label"] += 1
            continue
        raw = p.read_bytes()
        ok, reason = is_clean(raw, p.stem, forb)
        if not ok:
            stats[f"dropped_{reason}"] += 1
            continue
        dst_im = dst_img_dir / p.name
        dst_lb = dst_lbl_dir / f"{p.stem}.txt"
        link_or_copy(p, dst_im)
        dst_lb.write_text(collapse_yolo_to_person(lbl.read_text(encoding="utf-8", errors="ignore")), encoding="utf-8")
        kept_paths.append(dst_im.resolve().as_posix())
        stats["kept"] += 1
    return kept_paths, stats


def stage_uddd_zip(zip_path: Path, out_root: Path, forb: dict, *, stride: int = 3) -> tuple[list[str], Counter]:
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
        sampled = train_imgs[::max(1, stride)]
        for n in sampled:
            stem = Path(n).stem
            lbl_name = f"datasets/labels/train/{stem}.txt"
            if lbl_name not in zf.namelist():
                stats["missing_label"] += 1
                continue
            raw = zf.read(n)
            ok, reason = is_clean(raw, f"uddd_{stem}", forb)
            if not ok or stem in forb["stems"]:
                stats[f"dropped_{reason or 'stem'}"] += 1
                continue
            dst_im = dst_img_dir / f"uddd_{Path(n).name}"
            dst_lb = dst_lbl_dir / f"uddd_{stem}.txt"
            if not dst_im.exists():
                dst_im.write_bytes(raw)
            dst_lb.write_text(collapse_yolo_to_person(zf.read(lbl_name).decode("utf-8", errors="ignore")), encoding="utf-8")
            kept_paths.append(dst_im.resolve().as_posix())
            stats["kept"] += 1
    return kept_paths, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection_v4")
    parser.add_argument("--v3-train", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection/train.txt")
    parser.add_argument("--surface-val", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection/surface_val.txt")
    parser.add_argument("--aerial-val", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection/aerial_val.txt")
    parser.add_argument("--uddd-stride", type=int, default=3)
    parser.add_argument("--local-surface-repeat", type=int, default=1)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    forb = collect_forbidden_index(args.aerial_val)
    print(f"Forbidden reference index: {forb['count']} images")

    surface_paths: list[str] = []
    aerial_paths: list[str] = []
    source_stats: dict[str, dict] = {}

    # 1. Existing v3 verified train images
    v3_imgs = [x.strip() for x in args.v3_train.read_text(encoding="utf-8").splitlines() if x.strip()]
    v3_by_src = Counter()
    local_surface_core: list[str] = []
    for raw_p in v3_imgs:
        p = Path(raw_p)
        if not p.exists() or "DJI_0804" in p.name or p.stem in forb["stems"]:
            continue
        if sha256_bytes(p.read_bytes()) in forb["hashes"]:
            continue
        tag = f"{p.parent.parent.name}/{p.parent.name}"
        v3_by_src[tag] += 1
        resolved = p.resolve().as_posix()
        if any(k in tag for k in ("train_local", "train_ext", "mined_frames")):
            surface_paths.append(resolved)
            if "train_local" in tag or "train_ext" in tag:
                local_surface_core.append(resolved)
        else:
            aerial_paths.append(resolved)
    for tag, count in sorted(v3_by_src.items()):
        source_stats[f"v3:{tag}"] = {"kept": count}

    # Optional domain balancing boost for core surface/pool data
    if args.local_surface_repeat > 1:
        extra = local_surface_core * (args.local_surface_repeat - 1)
        surface_paths.extend(extra)
        source_stats["v3:local_surface_repeat_extra"] = {"kept": len(extra)}

    # 2. Untapped local external datasets (zero-leakage filtered + collapsed to class 0)
    uddd_zip = ROOT / "data/external/uddd_v2/datasets.zip"
    if uddd_zip.exists():
        uddd_kept, uddd_st = stage_uddd_zip(uddd_zip, args.out, forb, stride=args.uddd_stride)
        surface_paths.extend(uddd_kept)
        source_stats["ext_uddd_v2"] = dict(uddd_st)

    skpalu_img = DET_DATA_ROOT / "external/skpalu/images/train"
    skpalu_lbl = DET_DATA_ROOT / "external/skpalu/labels/train"
    if skpalu_img.exists():
        sk_kept, sk_st = stage_directory_source("ext_skpalu", skpalu_img, skpalu_lbl, args.out, forb)
        surface_paths.extend(sk_kept)
        source_stats["ext_skpalu"] = dict(sk_st)

    ai_img = DET_DATA_ROOT / "external/ai_drone_lifeguard/train/images"
    ai_lbl = DET_DATA_ROOT / "external/ai_drone_lifeguard/train/labels"
    if ai_img.exists():
        ai_kept, ai_st = stage_directory_source("ext_ai_drone", ai_img, ai_lbl, args.out, forb)
        surface_paths.extend(ai_kept)
        source_stats["ext_ai_drone"] = dict(ai_st)

    afo_img = ROOT / "data/external/afo_person_sample/images/train"
    afo_lbl = ROOT / "data/external/afo_person_sample/labels/train"
    if afo_img.exists():
        afo_kept, afo_st = stage_directory_source("ext_afo_train", afo_img, afo_lbl, args.out, forb)
        aerial_paths.extend(afo_kept)
        source_stats["ext_afo_train"] = dict(afo_st)

    # Interleave surface and aerial deterministically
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
    dual_val = surf_val + aer_val
    assert not (set(train_paths) & set(dual_val)), "Train/val path overlap detected!"

    train_txt = args.out / "train.txt"
    surf_txt = args.out / "surface_val.txt"
    aer_txt = args.out / "aerial_val.txt"
    dual_txt = args.out / "dual_val.txt"
    train_txt.write_text("\n".join(train_paths) + "\n", encoding="utf-8")
    surf_txt.write_text("\n".join(surf_val) + "\n", encoding="utf-8")
    aer_txt.write_text("\n".join(aer_val) + "\n", encoding="utf-8")
    dual_txt.write_text("\n".join(dual_val) + "\n", encoding="utf-8")

    root_pos = args.out.resolve().as_posix()
    yamls = {
        "v4_dual_val.yaml": (["Person"], dual_txt),
        "v4_surface_val.yaml": (["Person"], surf_txt),
        "v4_aerial_val.yaml": (["Person"], aer_txt),
        "v4_reviewer.yaml": (["person"], dual_txt),
    }
    for yname, (names, val_file) in yamls.items():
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
        dual_val=len(dual_val),
        sources=source_stats,
        leak_checks=dict(path_overlap=0, forbidden_reference_size=forb["count"]),
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
