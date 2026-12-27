"""Automated multi-model audit and deduplication for quarantined external detector images."""
import argparse
import base64
from collections import Counter, defaultdict
from hashlib import sha256
import html
import json
import math
from pathlib import Path
import shutil
import sys
import time

import cv2
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone_rescue.data.lineage import TASKS, audit
from drone_rescue.inference.joint import predict_detections, predict_tiled
from drone_rescue.tracking.geometry import iou


def xywh_to_xyxy(box):
    x, y, w, h = map(float, box)
    return (x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0)


def validate_box(box):
    x, y, w, h = map(float, box)
    return 0 < w <= 1 and 0 < h <= 1 and w / 2 - 1e-5 <= x <= 1 - w / 2 + 1e-5 and h / 2 - 1e-5 <= y <= 1 - h / 2 + 1e-5


def cluster_items(items: list[dict]) -> tuple[dict[str, str], dict[str, list[dict]]]:
    """Group items into connected components via near-duplicate match edges."""
    parent = {}

    def find(node):
        while parent.setdefault(node, node) != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for item in items:
        p = item["path"]
        find(p)
        for match_path, _ in item.get("matches", ()):
            union(p, match_path)

    groups = defaultdict(list)
    for item in items:
        groups[find(item["path"])].append(item)

    clusters = {}
    path_to_cluster = {}
    for idx, root in enumerate(sorted(groups)):
        cid = f"c{idx:04d}"
        members = sorted(groups[root], key=lambda r: r["path"])
        clusters[cid] = members
        for member in members:
            member["cluster_id"] = cid
            path_to_cluster[member["path"]] = cid
    return path_to_cluster, clusters


def select_cluster_representatives(members: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep all items for small clusters (<=3); uniformly sample larger near-duplicate bursts."""
    ordered = sorted(members, key=lambda r: r["path"])
    n = len(ordered)
    if n <= 3:
        return ordered, []
    keep_count = max(2, math.ceil(n / 3))
    keep_idx = sorted({round(i * (n - 1) / (keep_count - 1)) for i in range(keep_count)})
    kept = [ordered[i] for i in keep_idx]
    keep_set = set(keep_idx)
    skipped = [ordered[i] for i in range(n) if i not in keep_set]
    return kept, skipped


def decide_image(item: dict, model_preds: list[list[tuple[tuple[float, float, float, float], float]]]) -> tuple[str, dict]:
    """Cross-verify one image across 3 models with strict empty unanimity."""
    if len(model_preds) != 3:
        raise ValueError("expected predictions from 3 models")
    boxes = item.get("boxes", [])
    if item["source"] == "seadronessee" and boxes:
        for b in boxes:
            if not validate_box(b):
                return "ambiguous", dict(reason="invalid_upstream_box", boxes=boxes)
        gt_xyxy = [xywh_to_xyxy(b) for b in boxes]
        extras_per_model = []
        for preds in model_preds:
            extras = [(b, c) for b, c in preds if c >= 0.45 and all(iou(b, g) < 0.10 for g in gt_xyxy)]
            extras_per_model.append(extras)
        consensus = []
        for i in range(len(extras_per_model)):
            for b1, c1 in extras_per_model[i]:
                agree = 1 + sum(
                    1 for j in range(len(extras_per_model)) if j != i and any(iou(b1, b2) >= 0.30 for b2, _ in extras_per_model[j])
                )
                if agree >= 2:
                    consensus.append(dict(box=list(b1), conf=round(c1, 3), models=agree))
        if consensus:
            return "ambiguous", dict(reason="possible_unlabeled_person", consensus_extra=consensus)
        return "approved", dict(annotated=True, verified_empty=False, reason="upstream_swimmer_consistent")

    all_confs = [c for preds in model_preds for _, c in preds]
    if not all_confs:
        return "approved", dict(annotated=False, verified_empty=True, reason="unanimous_empty")
    max_conf = max(all_confs)
    reason = "possible_person_in_empty_candidate" if max_conf >= 0.20 else "weak_person_signal"
    return "ambiguous", dict(reason=reason, max_conf=round(max_conf, 3), det_counts=[len(p) for p in model_preds])


def has_external_train_match(members: list[dict], candidate_paths: set[str]) -> bool:
    return any(match_path not in candidate_paths for m in members for match_path, _ in m.get("matches", ()))


def render_ambiguous_html(items: list[dict]) -> str:
    cards = []
    for item in items[:200]:
        img = cv2.imread(item["path"])
        uri = ""
        if img is not None:
            h, w = img.shape[:2]
            scaled = cv2.resize(img, (320, max(1, round(h * 320 / w))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", scaled, [cv2.IMWRITE_JPEG_QUALITY, 72])
            if ok:
                uri = "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")
        meta = html.escape(json.dumps(item["decision"], ensure_ascii=False))
        cards.append(
            f'<div class="card"><img src="{uri}" loading="lazy">'
            f'<p><b>{html.escape(item["source"])}</b> · {html.escape(Path(item["path"]).name)} · {item["cluster_id"]}</p>'
            f'<small>{meta}</small></div>'
        )
    return (
        "<!doctype html><html><head><meta charset='utf-8'><title>Auto-Audit Ambiguous Queue</title>"
        "<style>body{font-family:system-ui;background:#0f172a;color:#e2e8f0;margin:20px}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px}"
        ".card{background:#1e293b;padding:10px;border-radius:8px}img{width:100%;border-radius:4px}"
        "small{color:#94a3b8;word-break:break-all}</style></head><body>"
        f"<h1>Ambiguous External Images ({len(items)} total, showing up to 200)</h1>"
        f"<div class='grid'>{''.join(cards)}</div></body></html>"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review", type=Path, default=ROOT / "outputs/experiments/joint_1214/review/review.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/experiments/joint_1216/auto_images")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--vram-fraction", type=float, default=0.30)
    p.add_argument("--sleep", type=float, default=0.015)
    p.add_argument("--low-priority", action="store_true")
    args = p.parse_args()

    if args.low_priority:
        try:
            psutil.Process().nice(getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10))
        except (psutil.Error, OSError, AttributeError):
            pass
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    torch.set_num_threads(2)

    items = [json.loads(line) for line in args.review.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    candidate_paths = {item["path"] for item in items}
    for item in items:
        path = Path(item["path"])
        if sha256(path.read_bytes()).hexdigest() != item["source_sha256"]:
            raise ValueError(f"sha256 mismatch: {path}")

    _, clusters = cluster_items(items)
    kept_items, dedup_skipped = [], []
    for cid in sorted(clusters):
        kept, skipped = select_cluster_representatives(clusters[cid])
        kept_items.extend(kept)
        dedup_skipped.extend(skipped)

    from ultralytics import YOLO
    m1 = YOLO(str(ROOT / "outputs/experiments/joint_1215/yolo11s_v2/detector/weights/best.pt"))
    m2 = YOLO(str(ROOT / "outputs/experiments/rescue_v2_1212/balanced/detector/weights/best.pt"))
    m3 = YOLO(str(ROOT.parent / "drone-rescue-detection/weights/pretrained/yolo11s.pt"))

    def infer_one(img):
        preds = []
        for idx, model in enumerate((m1, m2, m3)):
            dets = predict_tiled(
                lambda views: predict_detections(model, views, confidence=0.12, imgsz=640, device=args.device),
                [img], grid=2,
            )[0]
            if idx == 2:
                dets = [d for d in dets if d.class_id == 0]
            else:
                dets = [d for d in dets if d.class_id == 0]
            preds.append([(d.bbox, d.confidence) for d in dets])
        return preds

    approved, ambiguous = [], []
    with torch.inference_mode():
        for i, item in enumerate(kept_items):
            img = cv2.imread(item["path"])
            if img is None:
                raise ValueError(f"unreadable image {item['path']}")
            status, detail = decide_image(item, infer_one(img))
            item["decision"] = detail
            if status == "approved":
                approved.append(item)
            else:
                ambiguous.append(item)
            if args.sleep > 0:
                time.sleep(args.sleep)
            if (i + 1) % 200 == 0:
                print(f"audited {i + 1}/{len(kept_items)} (approved={len(approved)}, ambiguous={len(ambiguous)})", flush=True)

    # Hold out ~10% of clean, non-external-matched SeaDronesSee clusters as aerial_val.
    approved_clusters = defaultdict(list)
    for item in approved:
        approved_clusters[item["cluster_id"]].append(item)
    val_candidates = [
        cid for cid, members in sorted(approved_clusters.items())
        if all(m["source"] == "seadronessee" for m in members)
        and not has_external_train_match(clusters[cid], candidate_paths)
        and any(m["decision"]["annotated"] for m in members)
    ]
    aerial_val_clusters = set(val_candidates[::10])

    # Guard against any overlap with existing clean indices or pilot_val.
    forbidden_sha = set()
    sources_jsonl = ROOT / "outputs/experiments/rescue_v2_1212/index/sources.jsonl"
    if sources_jsonl.is_file():
        for line in sources_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                forbidden_sha.add(json.loads(line)["sha256"].lower())
    pilot_val = ROOT / "outputs/experiments/rescue_v2_1212/index/pilot_val.txt"
    if pilot_val.is_file():
        for p_str in pilot_val.read_text(encoding="utf-8").splitlines():
            if p_str.strip():
                forbidden_sha.add(sha256(Path(p_str).read_bytes()).hexdigest().lower())

    args.out.mkdir(parents=True, exist_ok=True)
    for sub in ("images", "labels"):
        (args.out / sub).mkdir(exist_ok=True)

    train_paths, val_paths, frame_rows = [], [], []
    seen_sha = set()
    for item in approved:
        digest = item["source_sha256"].lower()
        if digest in forbidden_sha or digest in seen_sha:
            continue
        seen_sha.add(digest)
        split = "val" if item["cluster_id"] in aerial_val_clusters else "train"
        dst_img = args.out / "images" / f"{digest}.jpg"
        dst_lbl = args.out / "labels" / f"{digest}.txt"
        if not dst_img.exists():
            try:
                dst_img.hardlink_to(item["path"])
            except OSError:
                shutil.copyfile(item["path"], dst_img)
        lines = "".join(f"0 {x} {y} {w} {h}\n" for x, y, w, h in item["boxes"]) if item["decision"]["annotated"] else ""
        dst_lbl.write_text(lines, encoding="utf-8")
        (val_paths if split == "val" else train_paths).append(dst_img.resolve().as_posix())
        group = f"seadronessee:{item['cluster_id']}" if item["source"] == "seadronessee" else f"buoys:{Path(item['path']).parent.name}"
        frame_rows.append(dict(
            source_sha256=digest,
            source=item["source"],
            frame=0,
            split=split,
            task="detector",
            group=group,
            session_id=item["cluster_id"],
            license=item["license"],
            license_ok=bool(item["license"] and "noncommercial" not in item["license"].lower()),
            valid=True,
            reviewed=False,
            audit_tier="auto_high_conf",
            annotated=item["decision"]["annotated"],
            verified_empty=item["decision"]["verified_empty"],
            cluster_id=item["cluster_id"],
        ))

    if set(train_paths) & set(val_paths):
        raise ValueError("train/aerial_val overlap")
    (args.out / "train.txt").write_text("\n".join(train_paths) + "\n", encoding="utf-8")
    (args.out / "aerial_val.txt").write_text("\n".join(val_paths) + "\n", encoding="utf-8")
    (args.out / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in frame_rows), encoding="utf-8")
    (args.out / "ambiguous_queue.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ambiguous), encoding="utf-8")
    (args.out / "ambiguous_review.html").write_text(render_ambiguous_html(ambiguous), encoding="utf-8")

    summary = dict(
        total_input=len(items),
        dedup_skipped=len(dedup_skipped),
        evaluated=len(kept_items),
        approved_total=len(frame_rows),
        approved_train=len(train_paths),
        approved_aerial_val=len(val_paths),
        approved_annotated=sum(1 for r in frame_rows if r["annotated"]),
        approved_verified_empty=sum(1 for r in frame_rows if r["verified_empty"]),
        approved_by_source=dict(Counter(r["source"] for r in frame_rows)),
        ambiguous_total=len(ambiguous),
        ambiguous_reasons=dict(Counter(r["decision"]["reason"] for r in ambiguous)),
        reviewed_true_count=sum(1 for r in frame_rows if r["reviewed"] is not False),
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
