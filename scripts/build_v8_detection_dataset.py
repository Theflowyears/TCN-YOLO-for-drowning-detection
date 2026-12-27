"""Build the leak-free, skpalu+buoy+consensus-bystander enriched v8 detection dataset."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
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
)
from scripts.build_v7_detection_dataset import norm_source_key, stage_pool
from scripts.historical_holdouts import protection
from scripts.triage_local_dvids import BLIND_CANDIDATES


def _load_yolo_boxes(lbl_path: Path) -> list[list[float]]:
    boxes: list[list[float]] = []
    if not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ps = line.split()
        if len(ps) >= 5:
            cx, cy, w, h = map(float, ps[1:5])
            boxes.append([max(0.0, cx - w / 2), max(0.0, cy - h / 2), min(1.0, cx + w / 2), min(1.0, cy + h / 2)])
    return boxes


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(area_a + area_b - inter, 1e-9)


def enrich_consensus_bystanders(
    pool_name: str,
    img_paths: list[str],
    m1,
    m2,
    *,
    conf1: float = 0.60,
    conf2: float = 0.55,
    match_iou: float = 0.55,
    gt_clear_iou: float = 0.15,
    device: str = "cuda:0",
) -> dict:
    """Append 2-model high-confidence consensus COCO person boxes strictly on staged train pools."""
    added_boxes = 0
    modified_imgs = 0
    if not img_paths:
        return {"pool": pool_name, "images": 0, "modified_imgs": 0, "added_boxes": 0}
    use_half = str(device).startswith("cuda")
    b1_list: list[np.ndarray] = []
    for p_str in img_paths:
        r1 = m1.predict(p_str, imgsz=640, half=use_half, conf=conf1, iou=0.55, classes=[0], device=device, verbose=False)[0]
        b1_list.append(r1.boxes.xyxyn.cpu().numpy() if r1.boxes is not None and len(r1.boxes) else np.zeros((0, 4), dtype=float))
    b2_list: list[np.ndarray] = []
    for p_str in img_paths:
        r2 = m2.predict(p_str, imgsz=640, half=use_half, conf=conf2, iou=0.55, classes=[0], device=device, verbose=False)[0]
        b2_list.append(r2.boxes.xyxyn.cpu().numpy() if r2.boxes is not None and len(r2.boxes) else np.zeros((0, 4), dtype=float))
    for p_str, b1, b2 in zip(img_paths, b1_list, b2_list, strict=True):
        if len(b1) == 0 or len(b2) == 0:
            continue
        lbl_p = Path(p_str.replace("/images/", "/labels/")).with_suffix(".txt")
        gt_boxes = [np.asarray(g, dtype=float) for g in _load_yolo_boxes(lbl_p)]
        accepted: list[np.ndarray] = []
        used2: set[int] = set()
        for a in b1:
            best_j, best_iou = -1, 0.0
            for j, b in enumerate(b2):
                if j in used2:
                    continue
                v = _iou(a, b)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_j < 0 or best_iou < match_iou:
                continue
            avg = np.clip(0.5 * (a + b2[best_j]), 0.0, 1.0)
            w, h = float(avg[2] - avg[0]), float(avg[3] - avg[1])
            area = w * h
            ar = h / max(w, 1e-6)
            if not (0.0005 <= area <= 0.70 and 0.25 <= ar <= 4.5):
                continue
            if any(_iou(avg, g) >= gt_clear_iou for g in gt_boxes):
                continue
            if any(_iou(avg, c) >= 0.30 for c in accepted):
                continue
            used2.add(best_j)
            accepted.append(avg)
        if accepted:
            existing = lbl_p.read_text(encoding="utf-8") if lbl_p.exists() else ""
            lines = [ln for ln in existing.splitlines() if ln.strip()]
            for c in accepted:
                cx, cy = 0.5 * (c[0] + c[2]), 0.5 * (c[1] + c[3])
                w, h = c[2] - c[0], c[3] - c[1]
                lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            lbl_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            added_boxes += len(accepted)
            modified_imgs += 1
    return {
        "pool": pool_name,
        "images": len(img_paths),
        "modified_imgs": modified_imgs,
        "added_boxes": added_boxes,
    }


def _evenly_subsample(items: list[str], n: int) -> list[str]:
    if len(items) <= n or n <= 0:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection_v8")
    p.add_argument("--v6-dir", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection_v6")
    p.add_argument("--skpalu-dir", type=Path, default=DET_DATA_ROOT / "external/skpalu")
    p.add_argument("--buoys-dir", type=Path, default=ROOT / "data/external/rescue_v2_candidates/buoys")
    p.add_argument("--coco-primary", type=Path, default=ROOT / "weights/pretrained/yolo11l.pt")
    p.add_argument("--coco-secondary", type=Path, default=ROOT / "weights/pretrained/yolov8m.pt")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--skip-consensus", action="store_true")
    p.add_argument("--max-buoys", type=int, default=220)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    staged_root = args.out / "staged"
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
    aerial_by_pool: dict[str, list[str]] = {
        "auto_images": [],
        "seadronessee_train": [],
        "mobdrone_train": [],
        "complexsea_train": [],
    }
    seen_surf_dhashes: list[int] = []
    pool_stats: dict[str, dict] = {}
    base_surf_pairs: dict[str, list[tuple[Path, Path]]] = {"train_local": [], "train_ext": []}

    # 1. Partition v6 clean dual train into copyable base surface pools vs aerial pools
    v6_dual = [x.strip() for x in (args.v6_dir / "dual_clean_train.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    for res in v6_dual:
        fp = Path(res)
        if not fp.exists():
            continue
        res_fwd = res.replace("\\", "/")
        if "/train_local/" in res_fwd or "/train_ext/" in res_fwd:
            pool_k = "train_local" if "/train_local/" in res_fwd else "train_ext"
            lbl = Path(res_fwd.replace("/images/", "/labels/")).with_suffix(".txt")
            base_surf_pairs[pool_k].append((fp, lbl))
        elif "ext_td2_clean" not in res_fwd:
            if "auto_images" in res_fwd:
                aerial_by_pool["auto_images"].append(fp.resolve().as_posix())
            elif "seadronessee_train" in res_fwd:
                aerial_by_pool["seadronessee_train"].append(fp.resolve().as_posix())
            elif "mobdrone_train" in res_fwd:
                aerial_by_pool["mobdrone_train"].append(fp.resolve().as_posix())
            elif "complexsea_train" in res_fwd:
                aerial_by_pool["complexsea_train"].append(fp.resolve().as_posix())
            elif "/images/train/" in res_fwd:
                # v6 base positive aerial frames (`images/train`) -> keep under auto_images bucket
                aerial_by_pool["auto_images"].append(fp.resolve().as_posix())

    # Stage base train_local and train_ext into staged_root so mirror labels are never modified
    staged_for_consensus: dict[str, list[str]] = {}
    for pname in ("train_local", "train_ext"):
        kept, st = stage_pool(
            pname, base_surf_pairs[pname], staged_root, forb, blocked_vids, seen_surf_dhashes,
            check_key=False, intra_dhash=-1, allow_empty=False,
        )
        pool_stats[pname] = dict(st)
        staged_for_consensus[pname] = kept
        surface_paths.extend(kept)

    # 2. All unique leak-free frames from traindata2 + drowing(DST1005)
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
    td2_kept, td2_st = stage_pool(
        "td2_dst_all", [td2_by_base[k] for k in sorted(td2_by_base)],
        staged_root, forb, blocked_vids, seen_surf_dhashes, check_key=True, intra_dhash=4,
    )
    pool_stats["td2_dst_all"] = dict(td2_st)
    staged_for_consensus["td2_dst_all"] = td2_kept
    surface_paths.extend(td2_kept)

    # 3. Clean extra surface pools (small_zoom, synbase_wx, swiftwater_w8, openwater_w7)
    for cname, idir, ldir, allow_e in [
        ("small_zoom", ROOT / "outputs/joint/yolo_small_positive_zoom/images/train_zoom", ROOT / "outputs/joint/yolo_small_positive_zoom/labels/train_zoom", False),
        ("synbase_wx", ROOT / "outputs/joint/synbase_weather_mix/images/train", ROOT / "outputs/joint/synbase_weather_mix/labels/train", True),
        ("swiftwater_w8", ROOT / "outputs/joint/yolo_swiftwater_wave8/images/swiftwater", ROOT / "outputs/joint/yolo_swiftwater_wave8/labels/swiftwater", True),
        ("openwater_w7", ROOT / "outputs/joint/yolo_openwater_wave7/images/openwater", ROOT / "outputs/joint/yolo_openwater_wave7/labels/openwater", True),
    ]:
        if not idir.exists():
            continue
        pairs = [
            (im_p, ldir / f"{im_p.stem}.txt")
            for im_p in sorted(idir.iterdir())
            if im_p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ]
        kept, st = stage_pool(
            cname, pairs, staged_root, forb, blocked_vids, seen_surf_dhashes,
            check_key=True, intra_dhash=4, allow_empty=allow_e,
        )
        pool_stats[cname] = dict(st)
        surface_paths.extend(kept)

    # 4. Stage SKPalu crowded pool swimmer dataset (check_clean + dhash dedup, all classes -> 0)
    if args.skpalu_dir.exists():
        sk_pairs: list[tuple[Path, Path]] = []
        for im_p in sorted(list(args.skpalu_dir.rglob("*.jpg")) + list(args.skpalu_dir.rglob("*.png"))):
            lb_p = Path(str(im_p).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt")
            if lb_p.exists():
                sk_pairs.append((im_p, lb_p))
        sk_kept, sk_st = stage_pool(
            "skpalu", sk_pairs, staged_root, forb, blocked_vids, seen_surf_dhashes,
            check_key=False, intra_dhash=3, allow_empty=False,
        )
        pool_stats["skpalu"] = dict(sk_st)
        surface_paths.extend(sk_kept)

    # 5. Stage buoys_neg hard water negatives (verified person-free by yolo11l conf>=0.25)
    from ultralytics import YOLO
    m_primary = YOLO(str(args.coco_primary))
    buoys_kept: list[str] = []
    if args.buoys_dir.exists():
        b_stats = Counter()
        b_imgs = sorted(list(args.buoys_dir.rglob("*.jpg")) + list(args.buoys_dir.rglob("*.png")))
        b_img_dir = staged_root / "buoys_neg" / "images"
        b_lbl_dir = staged_root / "buoys_neg" / "labels"
        b_img_dir.mkdir(parents=True, exist_ok=True)
        b_lbl_dir.mkdir(parents=True, exist_ok=True)
        for im_p in b_imgs:
            if len(buoys_kept) >= args.max_buoys:
                break
            raw = im_p.read_bytes()
            ok, dh, reason = check_clean(raw, im_p.stem, forb, check_key=False)
            if not ok or dh is None:
                b_stats[f"dropped_{reason}"] += 1
                continue
            if any((dh ^ edh).bit_count() <= 4 for edh in seen_surf_dhashes):
                b_stats["dropped_intra_dup"] += 1
                continue
            res = m_primary.predict(str(im_p), imgsz=640, conf=0.25, classes=[0], device=args.device, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                b_stats["dropped_has_person"] += 1
                continue
            seen_surf_dhashes.append(dh)
            dst_im = b_img_dir / f"buoys_neg_{im_p.name}"
            dst_lb = b_lbl_dir / f"buoys_neg_{im_p.stem}.txt"
            link_or_copy(im_p, dst_im)
            dst_lb.write_text("", encoding="utf-8")
            buoys_kept.append(dst_im.resolve().as_posix())
            b_stats["kept"] += 1
        pool_stats["buoys_neg"] = dict(b_stats)
        surface_paths.extend(buoys_kept)

    # 6. 2-model COCO consensus missing-bystander enrichment strictly on staged train_local, train_ext, td2_dst_all
    consensus_stats = {}
    if not args.skip_consensus:
        m_secondary = YOLO(str(args.coco_secondary))
        for pname in ("train_local", "train_ext", "td2_dst_all"):
            consensus_stats[pname] = enrich_consensus_bystanders(
                pname, staged_for_consensus[pname], m_primary, m_secondary, device=args.device,
            )

    # 7. Balanced aerial_train (~2,477 imgs so surface:aerial box balance approaches 50/50)
    aerial_paths: list[str] = []
    aerial_paths.extend(aerial_by_pool["auto_images"])
    aerial_paths.extend(_evenly_subsample(sorted(aerial_by_pool["seadronessee_train"]), 400))
    aerial_paths.extend(aerial_by_pool["mobdrone_train"])
    aerial_paths.extend(aerial_by_pool["complexsea_train"])
    pool_stats["aerial_base"] = {
        "auto_images_plus_train": len(aerial_by_pool["auto_images"]),
        "seadronessee_400": min(400, len(aerial_by_pool["seadronessee_train"])),
        "mobdrone": len(aerial_by_pool["mobdrone_train"]),
        "complexsea": len(aerial_by_pool["complexsea_train"]),
    }

    aer_dhashes: list[int] = []
    for cname, idir, ldir, cap in [
        ("maritime_small", ROOT / "outputs/joint/maritime_small_targets/images/train", ROOT / "outputs/joint/maritime_small_targets/labels/train", 250),
        ("surf_aer_rev", ROOT / "outputs/joint/yolo_surface_aerial_reviewed/images/surface_aerial", ROOT / "outputs/joint/yolo_surface_aerial_reviewed/labels/surface_aerial", 50),
    ]:
        if not idir.exists():
            continue
        pairs = [
            (im_p, ldir / f"{im_p.stem}.txt")
            for im_p in sorted(idir.iterdir())
            if im_p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ]
        kept, st = stage_pool(
            cname, pairs, staged_root, forb, blocked_vids, aer_dhashes,
            check_key=False, intra_dhash=2, allow_empty=False, max_items=cap,
        )
        pool_stats[cname] = dict(st)
        aerial_paths.extend(kept)

    # Interleave ~2:1 surface:aerial cleanly
    dual_paths: list[str] = []
    i = j = 0
    while i < len(surface_paths) or j < len(aerial_paths):
        for _ in range(2):
            if i < len(surface_paths):
                dual_paths.append(surface_paths[i])
                i += 1
        if j < len(aerial_paths):
            dual_paths.append(aerial_paths[j])
            j += 1

    # Hard leak verification against surface_val + aerial_val + forb hashes
    val_set = set(surf_val) | set(aer_val)
    val_hashes = {sha256_bytes(Path(x).read_bytes()) for x in val_set} | set(forb["hashes"])
    val_stems = {Path(x).stem for x in val_set}
    for res in dual_paths:
        rp = Path(res)
        assert res not in val_set, f"path overlap: {res}"
        assert rp.stem not in val_stems, f"stem overlap: {rp.stem}"
        assert sha256_bytes(rp.read_bytes()) not in val_hashes, f"sha256 overlap: {res}"

    surf_train_txt = args.out / "v8_surface_only.txt"
    dual_train_txt = args.out / "v8_dual_train.txt"
    out_surf_val = args.out / "surface_val.txt"
    out_aer_val = args.out / "aerial_val.txt"
    surf_train_txt.write_text("\n".join(surface_paths) + "\n", encoding="utf-8")
    dual_train_txt.write_text("\n".join(dual_paths) + "\n", encoding="utf-8")
    out_surf_val.write_text("\n".join(surf_val) + "\n", encoding="utf-8")
    out_aer_val.write_text("\n".join(aer_val) + "\n", encoding="utf-8")

    root_pos = args.out.resolve().as_posix()
    specs = {
        "v8_dual.yaml": (["Person"], dual_train_txt, out_surf_val),
        "v8_surface_only.yaml": (["Person"], surf_train_txt, out_surf_val),
        "v8_aerial_val.yaml": (["Person"], dual_train_txt, out_aer_val),
        "v8_reviewer.yaml": (["person"], dual_train_txt, out_surf_val),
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
        "consensus_bystanders": consensus_stats,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
