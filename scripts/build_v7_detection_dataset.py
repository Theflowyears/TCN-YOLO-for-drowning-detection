"""Build the expanded, audited, leak-free v7 dual-domain person detection dataset."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.build_v5_detection_dataset import (
    DET_DATA_ROOT,
    check_clean,
    clean_and_clip_yolo,
    collect_forbidden_index,
    dhash64_array,
    link_or_copy,
    sha256_bytes,
    source_key as _base_source_key,
)
from scripts.historical_holdouts import protection
from scripts.triage_local_dvids import BLIND_CANDIDATES


def norm_source_key(stem: str) -> str:
    s = re.sub(r"(_zoom|_tile)$", "", stem.lower())
    s = re.sub(r"__[0-9a-f]+_\d+$", "", s)
    return _base_source_key(s)


def stage_pool(
    pool_name: str,
    img_lbl_pairs: list[tuple[Path, Path]],
    out_root: Path,
    forb: dict,
    blocked_vids: set[str],
    seen_dhashes: list[int],
    *,
    check_key: bool = True,
    intra_dhash: int = 4,
    allow_empty: bool = False,
    max_items: int = 0,
) -> tuple[list[str], Counter]:
    stats = Counter()
    kept: list[str] = []
    dst_img_dir = out_root / pool_name / "images"
    dst_lbl_dir = out_root / pool_name / "labels"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    # Evenly subsample before decoding if max_items > 0 and candidate list is larger
    candidates = img_lbl_pairs
    if max_items > 0 and len(candidates) > max_items * 2:
        step = len(candidates) / (max_items * 2)
        candidates = [candidates[int(i * step)] for i in range(max_items * 2)]

    for img_p, lbl_p in candidates:
        stem_cf = img_p.stem.casefold()
        if any(bv in stem_cf for bv in blocked_vids):
            stats["dropped_blocked_video"] += 1
            continue
        if check_key:
            sk = norm_source_key(img_p.stem)
            if not sk or sk in forb["keys"]:
                stats["dropped_forb_key"] += 1
                continue
        raw = img_p.read_bytes()
        ok, dh, reason = check_clean(raw, img_p.stem, forb, check_key=False)
        if not ok or dh is None:
            stats[f"dropped_{reason}"] += 1
            continue
        if intra_dhash >= 0 and any((dh ^ edh).bit_count() <= intra_dhash for edh in seen_dhashes):
            stats["dropped_intra_dup"] += 1
            continue
        txt = lbl_p.read_text(encoding="utf-8", errors="ignore") if lbl_p.exists() else ""
        cleaned, clp, drp = clean_and_clip_yolo(txt)
        if not cleaned and not allow_empty:
            stats["dropped_empty"] += 1
            continue
        seen_dhashes.append(dh)
        stats["clipped_boxes"] += clp
        stats["dropped_boxes"] += drp
        dst_im = dst_img_dir / f"{pool_name}_{img_p.name}"
        dst_lb = dst_lbl_dir / f"{pool_name}_{img_p.stem}.txt"
        link_or_copy(img_p, dst_im)
        dst_lb.write_text(cleaned, encoding="utf-8")
        kept.append(dst_im.resolve().as_posix())
        stats["kept"] += 1
        if max_items > 0 and len(kept) >= max_items:
            break
    return kept, stats


def audit_pool_coco(
    pool_name: str,
    img_paths: list[str],
    coco_model,
    *,
    sample_n: int = 40,
    conf: float = 0.45,
    max_missing_rate: float = 0.125,
    device: str = "cuda:0",
) -> dict:
    """Flag unlabeled COCO people (conf >= 0.45 with IoU < 0.2 to all GT boxes)."""
    if not img_paths:
        return {"sampled": 0, "flagged": 0, "missing_rate": 0.0, "passed": True}
    step = max(1, len(img_paths) / min(sample_n, len(img_paths)))
    sample = [img_paths[int(i * step)] for i in range(min(sample_n, len(img_paths)))]
    flagged = 0
    for p_str in sample:
        im_p = Path(p_str)
        lbl_p = Path(p_str.replace("/images/", "/labels/")).with_suffix(".txt")
        gt = []
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                ps = line.split()
                if len(ps) >= 5:
                    cx, cy, w, h = map(float, ps[1:5])
                    gt.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        res = coco_model.predict(p_str, imgsz=640, conf=conf, classes=[0], device=device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue
        pb = res.boxes.xyxyn.cpu().numpy()
        has_unlabeled = False
        for b in pb:
            if not gt:
                has_unlabeled = True
                break
            best_iou = 0.0
            for g in gt:
                ix = max(0.0, min(b[2], g[2]) - max(b[0], g[0]))
                iy = max(0.0, min(b[3], g[3]) - max(b[1], g[1]))
                inter = ix * iy
                union = (b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter
                best_iou = max(best_iou, inter / max(union, 1e-9))
            if best_iou < 0.20:
                has_unlabeled = True
                break
        if has_unlabeled:
            flagged += 1
    rate = flagged / max(len(sample), 1)
    return {
        "pool": pool_name,
        "sampled": len(sample),
        "flagged": flagged,
        "missing_rate": round(rate, 4),
        "passed": rate <= max_missing_rate,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection_v7")
    p.add_argument("--v6-dir", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection_v6")
    p.add_argument("--coco-weights", type=Path, default=ROOT / "weights/pretrained/yolo11m.pt")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--skip-coco-audit", action="store_true")
    p.add_argument("--max-missing-rate", type=float, default=0.125)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    surf_val_txt = args.v6_dir / "surface_val.txt"
    aer_val_txt = args.v6_dir / "aerial_val.txt"
    surf_val = [Path(x.strip()).resolve().as_posix() for x in surf_val_txt.read_text(encoding="utf-8").splitlines() if x.strip()]
    aer_val = [Path(x.strip()).resolve().as_posix() for x in aer_val_txt.read_text(encoding="utf-8").splitlines() if x.strip()]

    forb = collect_forbidden_index(aer_val_txt)
    for x in surf_val + aer_val:
        sk = norm_source_key(Path(x).stem)
        if sk:
            forb["keys"].add(sk)
    hist = protection(ROOT / "outputs/joint")
    blocked_vids = {str(v).casefold() for v in hist["blocked"]["video"]} | {v.casefold() for v in BLIND_CANDIDATES} | {"dji_0804"}

    surface_paths: list[str] = []
    aerial_paths: list[str] = []
    seen_surf_dhashes: list[int] = []
    pool_stats: dict[str, dict] = {}

    # 1. Existing clean base surface (`train_local` + `train_ext`) + aerial (`seadronessee`, `mobdrone`, `afo`, `images/train`)
    v6_dual = [x.strip() for x in (args.v6_dir / "dual_clean_train.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    for res in v6_dual:
        fp = Path(res)
        if not fp.exists():
            continue
        if "train_local" in res or "train_ext" in res:
            surface_paths.append(res)
            im = cv2.imread(res)
            if im is not None:
                seen_surf_dhashes.append(dhash64_array(im))
        elif "ext_td2_clean" not in res:
            aerial_paths.append(res)
    pool_stats["v6_base"] = {"surface": len(surface_paths), "aerial": len(aerial_paths)}

    # 2. All unique leak-free frames across raw/traindata2/{train,val,test} + raw/drowing(DST1005)
    td2_by_base: dict[str, tuple[Path, Path]] = {}
    for split in ("train", "val", "test"):
        img_d = DET_DATA_ROOT / f"raw/traindata2/images/{split}"
        lbl_d = DET_DATA_ROOT / f"raw/traindata2/labels/{split}"
        if not img_d.exists():
            continue
        for im_p in sorted(img_d.iterdir()):
            if im_p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            sk = norm_source_key(im_p.stem)
            if not sk or sk in forb["keys"]:
                continue
            base = im_p.stem.split(".rf.")[0]
            lb_p = lbl_d / f"{im_p.stem}.txt"
            if lb_p.exists():
                td2_by_base.setdefault(base, (im_p, lb_p))
    dst_root = DET_DATA_ROOT / "raw/drowing(DST1005)"
    if dst_root.exists():
        for im_p in sorted(dst_root.rglob("*.jpg")):
            sk = norm_source_key(im_p.stem)
            if not sk or sk in forb["keys"]:
                continue
            base = im_p.stem.split(".rf.")[0]
            lb_p = im_p.with_suffix(".txt")
            if lb_p.exists():
                td2_by_base.setdefault(base, (im_p, lb_p))
    td2_all_kept, td2_st = stage_pool(
        "td2_dst_all", [td2_by_base[k] for k in sorted(td2_by_base)],
        args.out / "staged", forb, blocked_vids, seen_surf_dhashes, check_key=True, intra_dhash=4,
    )
    pool_stats["td2_dst_all"] = dict(td2_st)

    # 3. Clean candidate local surface pools (will be audited for unlabeled COCO persons)
    candidate_pools = [
        ("small_zoom", ROOT / "outputs/joint/yolo_small_positive_zoom/images/train_zoom", ROOT / "outputs/joint/yolo_small_positive_zoom/labels/train_zoom", False, 0),
        ("synbase_wx", ROOT / "outputs/joint/synbase_weather_mix/images/train", ROOT / "outputs/joint/synbase_weather_mix/labels/train", True, 0),
        ("swiftwater_w8", ROOT / "outputs/joint/yolo_swiftwater_wave8/images/swiftwater", ROOT / "outputs/joint/yolo_swiftwater_wave8/labels/swiftwater", True, 0),
        ("paired_rescue", ROOT / "outputs/joint/yolo_paired_rescue/images/train", ROOT / "outputs/joint/yolo_paired_rescue/labels/train", False, 0),
        ("openwater_w5", ROOT / "outputs/joint/yolo_openwater_wave5/images/openwater", ROOT / "outputs/joint/yolo_openwater_wave5/labels/openwater", True, 0),
        ("openwater_w7", ROOT / "outputs/joint/yolo_openwater_wave7/images/openwater", ROOT / "outputs/joint/yolo_openwater_wave7/labels/openwater", True, 0),
    ]
    staged_candidates: dict[str, list[str]] = {"td2_dst_all": td2_all_kept}
    for cname, idir, ldir, allow_e, cap in candidate_pools:
        if not idir.exists():
            continue
        pairs = [
            (im_p, ldir / f"{im_p.stem}.txt")
            for im_p in sorted(idir.iterdir())
            if im_p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ]
        kept, st = stage_pool(
            cname, pairs, args.out / "staged", forb, blocked_vids, seen_surf_dhashes,
            check_key=True, intra_dhash=4, allow_empty=allow_e, max_items=cap,
        )
        pool_stats[cname] = dict(st)
        staged_candidates[cname] = kept

    # 4. Run COCO missing-person audit on every surface pool (reject > max_missing_rate unlabeled)
    audits = {}
    if not args.skip_coco_audit:
        from ultralytics import YOLO
        coco_model = YOLO(str(args.coco_weights))
        for cname, paths in staged_candidates.items():
            aud = audit_pool_coco(
                cname, paths, coco_model, max_missing_rate=args.max_missing_rate, device=args.device,
            )
            audits[cname] = aud
            if aud["passed"]:
                surface_paths.extend(paths)
            else:
                print(f"[REJECTED pool={cname}] missing_rate={aud['missing_rate']} ({aud['flagged']}/{aud['sampled']})")
    else:
        for paths in staged_candidates.values():
            surface_paths.extend(paths)

    # 5. Clean aerial supplement (`maritime_small_targets` subsampled + `yolo_surface_aerial_reviewed`)
    aer_dhashes: list[int] = []
    for cname, idir, ldir, cap in [
        ("maritime_small", ROOT / "outputs/joint/maritime_small_targets/images/train", ROOT / "outputs/joint/maritime_small_targets/labels/train", 800),
        ("surf_aer_rev", ROOT / "outputs/joint/yolo_surface_aerial_reviewed/images/surface_aerial", ROOT / "outputs/joint/yolo_surface_aerial_reviewed/labels/surface_aerial", 100),
    ]:
        if not idir.exists():
            continue
        pairs = [
            (im_p, ldir / f"{im_p.stem}.txt")
            for im_p in sorted(idir.iterdir())
            if im_p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ]
        kept, st = stage_pool(
            cname, pairs, args.out / "staged", forb, blocked_vids, aer_dhashes,
            check_key=False, intra_dhash=2, allow_empty=False, max_items=cap,
        )
        pool_stats[cname] = dict(st)
        aerial_paths.extend(kept)

    # Interleave 55-60% surface + 40-45% aerial cleanly
    dual_paths: list[str] = []
    i = j = 0
    while i < len(surface_paths) or j < len(aerial_paths):
        if i < len(surface_paths):
            dual_paths.append(surface_paths[i])
            i += 1
        if i < len(surface_paths) and len(surface_paths) > len(aerial_paths):
            dual_paths.append(surface_paths[i])
            i += 1
        if j < len(aerial_paths):
            dual_paths.append(aerial_paths[j])
            j += 1

    # Final hard leak verification against surface_val + aerial_val
    val_set = set(surf_val) | set(aer_val)
    val_hashes = {sha256_bytes(Path(x).read_bytes()) for x in val_set}
    val_stems = {Path(x).stem for x in val_set}
    for res in dual_paths:
        rp = Path(res)
        assert res not in val_set, f"path overlap: {res}"
        assert rp.stem not in val_stems, f"stem overlap: {rp.stem}"
        assert sha256_bytes(rp.read_bytes()) not in val_hashes, f"sha256 overlap: {res}"

    surf_train_txt = args.out / "surface_only_train.txt"
    dual_train_txt = args.out / "dual_clean_train.txt"
    out_surf_val = args.out / "surface_val.txt"
    out_aer_val = args.out / "aerial_val.txt"
    surf_train_txt.write_text("\n".join(surface_paths) + "\n", encoding="utf-8")
    dual_train_txt.write_text("\n".join(dual_paths) + "\n", encoding="utf-8")
    out_surf_val.write_text("\n".join(surf_val) + "\n", encoding="utf-8")
    out_aer_val.write_text("\n".join(aer_val) + "\n", encoding="utf-8")

    root_pos = args.out.resolve().as_posix()
    specs = {
        "v7_dual.yaml": (["Person"], dual_train_txt, out_surf_val),
        "v7_surface_only.yaml": (["Person"], surf_train_txt, out_surf_val),
        "v7_aerial_val.yaml": (["Person"], dual_train_txt, out_aer_val),
        "v7_reviewer.yaml": (["person"], dual_train_txt, out_surf_val),
    }
    for yname, (names, tr_f, va_f) in specs.items():
        (args.out / yname).write_text(
            yaml.safe_dump({
                "path": root_pos,
                "train": tr_f.resolve().as_posix(),
                "val": va_f.resolve().as_posix(),
                "names": names,
            }),
            encoding="utf-8",
        )

    manifest = {
        "surface_train": len(surface_paths),
        "aerial_train": len(aerial_paths),
        "dual_train": len(dual_paths),
        "surface_val": len(surf_val),
        "aerial_val": len(aer_val),
        "pool_stats": pool_stats,
        "coco_audits": audits,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
